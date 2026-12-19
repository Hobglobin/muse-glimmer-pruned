"""Day-1 baselines in one runtime (HF transformers, bf16, batch 1, greedy).

  A  dense greedy decoding
  B  DFlash-2 drafter -> dense verification

Outputs
  results/refs.jsonl        dense reference token ids for every eval prompt (source of truth for correctness)
  results/baseline_*.jsonl  per-run timing rows
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402


class ForwardCounter:
    """Counts dense-model forward passes (one lm_head call per forward) = decode cycles."""

    def __init__(self, model):
        self.n = 0
        model.lm_head.register_forward_hook(self._hook)

    def _hook(self, *_):
        self.n += 1


def gen(model, ids, n_new, drafter=None, fixed=True):
    kw = dict(max_new_tokens=n_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    if fixed:
        kw["min_new_tokens"] = n_new
    if drafter is not None:
        kw.update(assistant_model=drafter, speculation_type="dflash")
    x = torch.tensor([ids], device="cuda")
    with g.CudaTimer() as t:
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
    return out[0, len(ids):].tolist(), t.ms


def prefill_ms(model, ids):
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad(), g.CudaTimer() as t:
        model(input_ids=x, logits_to_keep=1)
    return t.ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="A")  # B (DFlash-2) runs in llama.cpp only: bench_llamacpp.py
    ap.add_argument("--refs", action="store_true", help="also write dense references for all eval prompts")
    ap.add_argument("--ref-max-new", type=int, default=512)
    ap.add_argument("--timing-prompts", type=int, default=2, help="per category")
    ap.add_argument("--lens", default="128:5,512:3", help="new_tokens:repeats")
    ap.add_argument("--n-layers", type=int, default=None, help="smoke test only")
    args = ap.parse_args()

    model, tok = g.load(n_layers=args.n_layers)
    counter = ForwardCounter(model)
    drafter = g.load_drafter() if "B" in args.configs else None
    prompts = g.load_prompts("eval")
    meta = g.env_info()

    if args.refs:
        rows = []
        for i, p in enumerate(prompts):
            ids = g.encode(tok, p["prompt"])
            out, ms = gen(model, ids, args.ref_max_new, fixed=False)
            rows.append({"i": i, "cat": p["cat"], "prompt_ids": ids, "ref_ids": out, "ms": ms})
            print(f"ref {i:02d} {p['cat']:6s} {len(out):4d} tok {len(out) / ms * 1000:6.1f} tok/s", flush=True)
        g.write_jsonl(g.RESULTS / "refs.jsonl", rows)

    cats = sorted({p["cat"] for p in prompts})
    sel = [i for c in cats for i in [j for j, p in enumerate(prompts) if p["cat"] == c][: args.timing_prompts]]
    lens = [tuple(map(int, s.split(":"))) for s in args.lens.split(",")]

    for cfg in args.configs.split(","):
        d = drafter if cfg == "B" else None
        rows = []
        for i in sel:
            ids = g.encode(tok, prompts[i]["prompt"])
            gen(model, ids, 16, d)  # warm-up
            ttft = sorted(prefill_ms(model, ids) for _ in range(5))[2]
            for n_new, reps in lens:
                for r in range(reps):
                    counter.n = 0
                    out, ms = gen(model, ids, n_new, d)
                    cycles = counter.n - 1  # first forward is prefill
                    decode_ms = ms - ttft
                    rows.append({"cfg": cfg, "i": i, "cat": prompts[i]["cat"], "prompt_len": len(ids), "n_new": n_new,
                                 "rep": r, "total_ms": ms, "ttft_ms": ttft, "decode_tok_s": (len(out) - 1) / decode_ms * 1000,
                                 "e2e_tok_s": len(out) / ms * 1000, "cycles": cycles,
                                 "tok_per_cycle": (len(out) - 1) / max(cycles, 1), "out_ids": out})
                    print(f"{cfg} p{i:02d} n={n_new} r{r} decode {rows[-1]['decode_tok_s']:6.1f} tok/s "
                          f"ttft {ttft:6.1f} ms  tok/cycle {rows[-1]['tok_per_cycle']:.2f}", flush=True)
        g.write_jsonl(g.RESULTS / f"baseline_{cfg}.jsonl", [dict(r, meta=meta) for r in rows])

    if "A" in args.configs and "B" in args.configs:
        A =[json.loads(l) for l in open(g.RESULTS / "baseline_A.jsonl")]
        B = [json.loads(l) for l in open(g.RESULTS / "baseline_B.jsonl")]
        ref = {(r["i"], r["n_new"]): r["out_ids"] for r in A if r["rep"] == 0}
        match = [r["out_ids"] == ref[(r["i"], r["n_new"])] for r in B]
        print(f"B vs A exact token match: {sum(match)}/{len(match)}")


if __name__ == "__main__":
    main()
