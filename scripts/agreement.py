"""Teacher-forced top-1 agreement of a sparse mode with the dense reference (eval set).

The prompt is processed densely; sparsity applies to generated positions only (as in self-speculation,
where the prompt is prefilled by the dense model). Each position's prediction is conditioned on the dense
reference prefix, which is exactly the condition under which a draft token is accepted.

From each sequence's match pattern we also compute the expected tokens committed per cycle for block size k:
accepted prefix (stops at the first mismatch, max k) + 1 correction/bonus token from verification.

Usage:
  agreement.py --mode oracle --keep 1.0,0.8,0.6,0.4,0.2,0.1
  agreement.py --mode router --experts 32 --top 4,8,12,16 --routing results/routing_E32.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402
import sparse as sp  # noqa: E402

BLOCKS = [2, 4, 8, 16]


def committed_per_cycle(match: list[bool], k: int) -> float:
    """Simulate greedy self-speculation over one sequence; returns mean tokens committed per verify cycle."""
    i, cycles, n = 0, 0, len(match)
    while i < n:
        acc = 0
        while acc < k and i + acc < n and match[i + acc]:
            acc += 1
        i += acc + 1  # accepted drafts + the dense model's own next token
        cycles += 1
    return n / cycles


@torch.no_grad()
def evaluate(model, refs, ctl):
    agree, nll_d, nll_s, n = 0, 0.0, 0.0, 0
    per_cat, cpc = {}, {k: [] for k in BLOCKS}
    for r in refs:
        ids = r["prompt_ids"] + r["ref_ids"]
        P = len(r["prompt_ids"])
        x = torch.tensor([ids], device="cuda")
        tgt = x[0, P:]
        ctl.apply_from = P - 1  # logits at P-1 predict the first generated token
        logits = model(input_ids=x).logits[0, P - 1 : -1].float()
        pred = logits.argmax(-1)
        m = (pred == tgt)
        agree += m.sum().item()
        n += len(tgt)
        nll_s += F.cross_entropy(logits, tgt, reduction="sum").item()
        c = per_cat.setdefault(r["cat"], [0, 0])
        c[0] += m.sum().item()
        c[1] += len(tgt)
        for k in BLOCKS:
            cpc[k].append(committed_per_cycle(m.tolist(), k))
    return {"top1_agree": agree / n, "ppl": float(torch.exp(torch.tensor(nll_s / n))), "tokens": n,
            "per_cat": {k: v[0] / v[1] for k, v in per_cat.items()},
            "committed_per_cycle": {k: sum(v) / len(v) for k, v in cpc.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="oracle")
    ap.add_argument("--keep", default="1.0,0.8,0.6,0.4,0.2,0.1")
    ap.add_argument("--top", default="4,8,16")
    ap.add_argument("--routing", default=None)
    ap.add_argument("--hot", default="0.21,0.56,0.90", help="static modes: GPU-resident fraction per layer")
    ap.add_argument("--hot-alloc", action="store_true", help="static mode: per-layer fractions from results/hot_alloc.json")
    ap.add_argument("--skip-layers", default="", help="static mode: also test skipping the FFN of the last N layers, e.g. 41,24,6")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-layers", type=int, default=None)
    args = ap.parse_args()

    model, _ = g.load(n_layers=args.n_layers)
    refs = [json.loads(l) for l in open(g.RESULTS / "refs.jsonl")][: args.limit]
    ctl = sp.SparseCtl()
    routing = None
    if args.routing:
        routing = sp.load_routing(args.routing, model)
    sp.patch(model, ctl, routing)

    rows = []
    ctl.mode = "dense"
    base = evaluate(model, refs, ctl)
    rows.append({"mode": "dense", **base})
    print(f"dense      agree {base['top1_agree']:.4f}  ppl {base['ppl']:.3f}")
    ctl.mode = args.mode
    I = g.mlps(model)[0].gate_proj.out_features
    if args.mode == "oracle":
        grid = [float(v) for v in args.keep.split(",")]
    elif args.mode == "static":
        grid = [("hot", float(v)) for v in args.hot.split(",")] + [("skip", int(v)) for v in args.skip_layers.split(",") if v]
        if args.hot_alloc:
            grid = [("alloc", float(v)) for v in args.hot.split(",")]
    elif args.mode == "static_router":
        grid = [(float(h), int(t)) for h in args.hot.split(",") for t in args.top.split(",")]
    else:
        grid = [int(v) for v in args.top.split(",")]
    stats = torch.load(g.RESULTS / "act_stats.pt") if args.mode.startswith("static") else None
    n_l = len(g.mlps(model))
    for v in grid:
        if args.mode == "oracle":
            ctl.keep_frac = v
            active = v
        elif args.mode == "static" and v[0] == "skip":
            ctl.static = sp.hot_masks(stats, [1.0] * (n_l - v[1]) + [0.0] * v[1])
            active = (n_l - v[1]) / n_l
        elif args.mode == "static" and v[0] == "alloc":
            fr = json.load(open(g.RESULTS / "hot_alloc.json"))[str(v[1])]
            ctl.static = sp.hot_masks(stats, fr)
            active = sum(fr) / len(fr)
        elif args.mode == "static":
            ctl.static = sp.hot_masks(stats, v[1])
            active = v[1]
        elif args.mode == "static_router":
            ctl.static = sp.hot_masks(stats, v[0])
            ctl.top_experts = v[1]
            ctl.stats = {"track": True}
        else:
            ctl.top_experts = v
            ctl.stats = {"track": True}
        res = evaluate(model, refs, ctl)
        if args.mode in ("router", "static_router"):
            fr = [x for li, xs in ctl.stats.items() if li != "track" for x in xs]
            active = sum(fr) / len(fr)
        res.update(active_frac=active, setting=v, ppl_change=res["ppl"] / base["ppl"] - 1)
        rows.append({"mode": args.mode, **res})
        print(f"{args.mode} {str(v):<12} active {active:5.1%}  agree {res['top1_agree']:.4f}  ppl {res['ppl']:.3f} "
              f"({res['ppl_change']:+.1%})  committed/cycle " +
              " ".join(f"k{k}={c:.2f}" for k, c in res["committed_per_cycle"].items()) +
              "  per-cat " + " ".join(f"{c}={a:.3f}" for c, a in res["per_cat"].items()), flush=True)
    g.write_jsonl(g.RESULTS / f"agreement_{args.mode}{args.tag}.jsonl", rows)


if __name__ == "__main__":
    main()
