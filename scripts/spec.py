"""Day 6: Experiment C - self-speculative decoding (sparse Glimmer drafts, dense Glimmer verifies). Batch 1, greedy.

cycle:  sparse(gather) decodes k draft tokens on top of the shared KV cache
        -> roll the cache back -> one dense forward over [last committed, d1..dk]
        -> accept the longest prefix where dense argmax == draft, plus the dense model's own next token
        -> roll back the rejected positions.
Accepted positions end up with dense-computed KV, so drafting always continues from exact dense history.

Correctness: committed ids are compared with results/refs.jsonl (dense greedy, token-by-token).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402
import sparse as sp  # noqa: E402


@torch.no_grad()
def self_spec(model, ctl, prompt_ids, n_new, k, top_experts, eos=None):
    dev = "cuda"
    ctl.mode = "dense"
    out = model(input_ids=torch.tensor([prompt_ids], device=dev), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    cache.activate_past_recording()
    nxt = out.logits[0, -1].argmax().item()
    committed = [nxt]
    t = {"draft_ms": 0.0, "verify_ms": 0.0, "cycles": 0, "accepted": 0, "drafted": 0}
    while len(committed) < n_new and nxt != eos:
        drafts, tok_in = [], nxt
        ctl.mode, ctl.top_experts = "gather", top_experts
        with g.CudaTimer() as td:
            for _ in range(k):
                o = model(input_ids=torch.tensor([[tok_in]], device=dev), past_key_values=cache, use_cache=True)
                tok_in = o.logits[0, -1].argmax().item()
                drafts.append(tok_in)
        cache.crop(-k)
        ctl.mode = "dense"
        with g.CudaTimer() as tv:
            o = model(input_ids=torch.tensor([[nxt] + drafts], device=dev), past_key_values=cache, use_cache=True)
            v = o.logits[0].argmax(-1).tolist()  # k+1 dense predictions
        acc = 0
        while acc < k and drafts[acc] == v[acc]:
            acc += 1
        cache.crop(-(k - acc))  # keep KV for nxt + accepted drafts
        new = drafts[:acc] + [v[acc]]
        committed += new
        nxt = v[acc]
        t["draft_ms"] += td.ms
        t["verify_ms"] += tv.ms
        t["cycles"] += 1
        t["accepted"] += acc
        t["drafted"] += k
    return committed[:n_new], t


@torch.no_grad()
def dense_greedy(model, ctl, prompt_ids, n_new):
    """Plain dense decode with the same manual loop (same runtime overheads) for a fair A comparison."""
    dev = "cuda"
    ctl.mode = "dense"
    out = model(input_ids=torch.tensor([prompt_ids], device=dev), use_cache=True, logits_to_keep=1)
    cache, nxt = out.past_key_values, out.logits[0, -1].argmax().item()
    ids = [nxt]
    for _ in range(n_new - 1):
        o = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
        nxt = o.logits[0, -1].argmax().item()
        ids.append(nxt)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing", required=True)
    ap.add_argument("--top", default="8")
    ap.add_argument("--blocks", default="2,4,8,16")
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--per-cat", type=int, default=4, help="prompts per eval category")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--n-layers", type=int, default=None)
    args = ap.parse_args()

    model, _ = g.load(n_layers=args.n_layers)
    ctl = sp.SparseCtl()
    sp.patch(model, ctl, sp.load_routing(args.routing, model))
    sp.prepare_gather(model)
    allrefs = [json.loads(l) for l in open(g.RESULTS / "refs.jsonl")]
    refs = [r for c in sorted({r["cat"] for r in allrefs}) for r in [x for x in allrefs if x["cat"] == c][: args.per_cat]]
    meta = g.env_info()
    rows = []

    for r in refs[:1]:  # warm-up
        self_spec(model, ctl, r["prompt_ids"], 16, 4, int(args.top.split(",")[0]))
        dense_greedy(model, ctl, r["prompt_ids"], 16)

    for r in refs:
        n = min(args.n_new, len(r["ref_ids"]))
        for rep in range(args.reps):
            with g.CudaTimer() as tA:
                ids_a = dense_greedy(model, ctl, r["prompt_ids"], n)
            rows.append({"cfg": "A-loop", "i": r["i"], "cat": r["cat"], "n": n, "rep": rep, "ms": tA.ms,
                         "tok_s": n / tA.ms * 1000, "match_ref": ids_a == r["ref_ids"][:n]})
            for top in map(int, args.top.split(",")):
                for k in map(int, args.blocks.split(",")):
                    with g.CudaTimer() as tC:
                        ids_c, t = self_spec(model, ctl, r["prompt_ids"], n, k, top)
                    first_diff = next((j for j, (x, y) in enumerate(zip(ids_c, r["ref_ids"])) if x != y), None)
                    rows.append({"cfg": "C", "i": r["i"], "cat": r["cat"], "n": n, "rep": rep, "k": k, "top": top,
                                 "ms": tC.ms, "tok_s": n / tC.ms * 1000, "speedup_vs_loop": tA.ms / tC.ms,
                                 "committed_per_cycle": (n - 1) / max(t["cycles"], 1),
                                 "accept_rate": t["accepted"] / max(t["drafted"], 1),
                                 "draft_ms_per_tok": t["draft_ms"] / max(t["drafted"], 1),
                                 "verify_ms_per_cycle": t["verify_ms"] / max(t["cycles"], 1),
                                 "match_ref": ids_c == r["ref_ids"][:n], "first_diff": first_diff})
                    x = rows[-1]
                    with open(g.RESULTS / "spec_C.partial.jsonl", "a") as f:
                        f.write(json.dumps(dict(x, meta=meta)) + "\n")
                    print(f"p{r['i']:02d} {r['cat']:5s} top{top:<2d} k={k:<2d} {x['tok_s']:6.1f} tok/s (A-loop {n / tA.ms * 1000:5.1f}) "
                          f"x{x['speedup_vs_loop']:.2f}  commit/cycle {x['committed_per_cycle']:.2f} accept {x['accept_rate']:.2f}  "
                          f"draft {x['draft_ms_per_tok']:.1f} ms/tok verify {x['verify_ms_per_cycle']:.1f} ms  match {x['match_ref']}", flush=True)
    g.write_jsonl(g.RESULTS / "spec_C.jsonl", [dict(r, meta=meta) for r in rows])


if __name__ == "__main__":
    main()
