"""Summarize task_eval results: accuracy, paired deltas vs dense, DFlash-2 acceptance, decode speed."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

models = [m for m in ("dense", "p10", "slim", "p20") if (g.RESULTS / f"task_{m}.jsonl").exists()]
R = {m: {(r["cat"], r["k"]): r for r in map(json.loads, open(g.RESULTS / f"task_{m}.jsonl"))} for m in models}
cats = ["gsm8k", "code", "json"]


def boot_ci(pairs, n=4000, seed=0):
    rng = random.Random(seed)
    d = [b - a for a, b in pairs]
    xs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return xs[int(0.025 * n)], xs[int(0.975 * n)]


out = []
for m in models:
    for c in cats + ["all"]:
        rows = [r for (cc, _), r in R[m].items() if c in ("all", cc)]
        if not rows:
            continue
        acc = sum(r["ok"] for r in rows) / len(rows)
        dn = sum(r["draft_n"] or 0 for r in rows)
        da = sum(r["draft_accepted"] or 0 for r in rows)
        toks = sum(r["n_out"] for r in rows)
        secs = sum(r["n_out"] / r["decode_tok_s"] for r in rows if r["decode_tok_s"])
        row = {"model": m, "cat": c, "n": len(rows), "acc": acc, "accept": da / dn if dn else None,
               "decode_tok_s": toks / secs, "trunc": sum(r["truncated"] for r in rows) / len(rows),
               "mean_out": toks / len(rows)}
        if m != "dense" and "dense" in R:
            keys = [k for k in R[m] if k in R["dense"] and c in ("all", k[0])]
            pairs = [(int(R["dense"][k]["ok"]), int(R[m][k]["ok"])) for k in keys]
            row["delta"] = sum(b - a for a, b in pairs) / len(pairs)
            row["ci"] = boot_ci(pairs)
            row["lost"] = sum(a and not b for a, b in pairs)
            row["gained"] = sum(b and not a for a, b in pairs)
            row["identical_out"] = sum(R[m][k]["out_ids"] == R["dense"][k]["out_ids"] for k in keys) / len(keys)
        out.append(row)

print(f"{'model':6} {'cat':6} {'n':>4} {'acc':>6} {'Δ vs dense (95% CI)':>24} {'lost/gained':>11} {'same out':>8} "
      f"{'accept':>7} {'tok/s':>6} {'trunc':>6}")
for r in out:
    d = f"{r['delta']*100:+.1f} ({r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f})" if "delta" in r else ""
    lg = f"{r['lost']}/{r['gained']}" if "lost" in r else ""
    so = f"{r['identical_out']:.0%}" if "identical_out" in r else ""
    print(f"{r['model']:6} {r['cat']:6} {r['n']:>4} {r['acc']*100:6.1f} {d:>24} {lg:>11} {so:>8} "
          f"{r['accept']*100:6.1f}% {r['decode_tok_s']:6.0f} {r['trunc']*100:5.1f}%")
json.dump(out, open(g.RESULTS / "prune_summary.json", "w"), indent=1)
