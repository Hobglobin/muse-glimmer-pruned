"""Day-2 activation profiling on the calibration set.

1. Dense greedy continuation (128 tokens) for each calibration prompt -> data/calib_seqs.jsonl
2. Teacher-forced pass over prompt+continuation with hooks on every text MLP:
   - per-neuron: mean |a|, mean a^2, frequency in the per-token top-20%
   - per-layer: relative FFN output error when keeping only the top-k% neurons (oracle)
   - a random sample of tokens: activations a (fp16) and MLP input x (fp16) -> data/acts/L{li}.pt
Shared system-prompt tokens are excluded.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

KEEP = [0.1, 0.2, 0.4, 0.6, 0.8]


def continuations(model, tok, prompts, n_new, bs):
    pad = tok.pad_token_id if tok.pad_token_id is not None else 200018
    seqs = []
    for b in range(0, len(prompts), bs):
        batch = [g.encode(tok, p["prompt"]) for p in prompts[b : b + bs]]
        L = max(map(len, batch))
        x = torch.tensor([[pad] * (L - len(s)) + s for s in batch], device="cuda")
        am = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in batch], device="cuda")
        out = model.generate(input_ids=x, attention_mask=am, max_new_tokens=n_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=pad)
        for s, o in zip(batch, out[:, L:].tolist()):
            o = o[: o.index(pad)] if pad in o else o
            seqs.append({"prompt_ids": s, "cont_ids": o})
        print(f"continuations {len(seqs)}/{len(prompts)}", flush=True)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--sample", type=int, default=16384)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    model, tok = g.load(n_layers=args.n_layers)
    prompts = g.load_prompts("calib")[: args.limit]
    seq_path = g.DATA / "calib_seqs.jsonl"
    if seq_path.exists() and args.limit is None:
        seqs = [json.loads(l) for l in open(seq_path)]
    else:
        seqs = continuations(model, tok, prompts, args.n_new, args.bs)
        g.write_jsonl(seq_path, seqs)

    pre = 0  # shared prefix (system prompt) length
    a, b = seqs[0]["prompt_ids"], seqs[1]["prompt_ids"]
    while pre < min(len(a), len(b)) and all(len(s["prompt_ids"]) > pre and s["prompt_ids"][pre] == a[pre] for s in seqs):
        pre += 1
    n_tok = sum(len(s["prompt_ids"]) + len(s["cont_ids"]) - pre for s in seqs)
    p_keep = min(1.0, args.sample / n_tok)
    print(f"shared prefix {pre} tokens, profiled tokens {n_tok}, sample prob {p_keep:.3f}")

    mlps = g.mlps(model)
    n_l, I, H = len(mlps), mlps[0].gate_proj.out_features, mlps[0].gate_proj.in_features
    dev = "cuda"
    s_abs = torch.zeros(n_l, I, device=dev, dtype=torch.float64)
    s_sq = torch.zeros(n_l, I, device=dev, dtype=torch.float64)
    top20 = torch.zeros(n_l, I, device=dev, dtype=torch.float64)
    err = torch.zeros(n_l, len(KEEP), device=dev, dtype=torch.float64)
    n_err = 0
    samp_a = [[] for _ in range(n_l)]
    samp_x = [[] for _ in range(n_l)]
    state = {"sel": None}
    gen = torch.Generator(device="cpu").manual_seed(0)

    def mlp_pre(li):
        def hook(mod, inp):
            x = inp[0][0, pre:]
            if state["sel"] is not None:
                samp_x[li].append(x[state["sel"]].to(torch.float16).cpu())
        return hook

    def down_pre(li):
        def hook(mod, inp):
            nonlocal n_err
            h = inp[0][0, pre:].float()  # [T,I]
            ah = h.abs()
            s_abs[li] += ah.sum(0)
            s_sq[li] += (h * h).sum(0)
            k20 = int(0.2 * I)
            top20[li].index_put_((ah.topk(k20, dim=-1).indices.flatten(),), torch.ones(1, device=dev, dtype=torch.float64), accumulate=True)
            if state["sel"] is not None and len(state["sel"]):
                hs = h[state["sel"]]
                samp_a[li].append(hs.to(torch.float16).cpu())
                W = mod.weight.float()
                y = hs @ W.T
                order = hs.abs().argsort(dim=-1, descending=True)
                for j, kf in enumerate(KEEP):
                    m = torch.zeros_like(hs).scatter_(-1, order[:, : int(kf * I)], 1.0)
                    err[li, j] += ((y - (hs * m) @ W.T).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)).sum()
        return hook

    for li, mlp in enumerate(mlps):
        mlp.register_forward_pre_hook(mlp_pre(li))
        mlp.down_proj.register_forward_pre_hook(down_pre(li))

    total = 0
    with torch.no_grad():
        for si, s in enumerate(seqs):
            ids = s["prompt_ids"] + s["cont_ids"]
            T = len(ids) - pre
            sel = (torch.rand(T, generator=gen) < p_keep).nonzero().squeeze(-1)
            state["sel"] = sel.to(dev)
            n_err += len(sel)
            model(input_ids=torch.tensor([ids], device=dev), logits_to_keep=1)
            total += T
            if si % 50 == 0:
                print(f"profiled {si}/{len(seqs)} seqs, {total} tokens", flush=True)

    out = g.DATA / "acts"
    out.mkdir(exist_ok=True)
    for li in range(n_l):
        torch.save({"a": torch.cat(samp_a[li]), "x": torch.cat(samp_x[li])}, out / f"L{li:02d}.pt")
    stats = {"mean_abs": (s_abs / total).float().cpu(), "mean_sq": (s_sq / total).float().cpu(),
             "top20_freq": (top20 / total).float().cpu(), "keep": KEEP, "rel_err": (err / n_err).float().cpu(),
             "tokens": total, "prefix": pre}
    torch.save(stats, g.RESULTS / "act_stats.pt")

    print("\nlayer  rel FFN-output error when keeping top-k% neurons (oracle)")
    print("        " + "  ".join(f"{int(k * 100):>5d}%" for k in KEEP))
    for li in range(n_l):
        print(f"L{li:02d}    " + "  ".join(f"{v:6.3f}" for v in stats["rel_err"][li].tolist()))


if __name__ == "__main__":
    main()
