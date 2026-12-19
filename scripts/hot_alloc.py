"""Per-layer GPU-resident (hot) fractions under a fixed total budget, allocated by sensitivity.

For each layer, measures on the profiling sample how much of the activation vector a static hot set misses
(relative L2 of the dropped neurons' activations, hot set ranked by top-20% frequency), at fractions 0..1 in 2% steps.
Then greedily gives each 2% slice of budget to the layer whose error drops most. Output: results/hot_alloc.json (or argv[2]); budgets from argv[1], e.g. 0.9,0.8
"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

torch.set_num_threads(8)
stats = torch.load(g.RESULTS / "act_stats.pt")
n_l = stats["top20_freq"].shape[0]
grid = torch.linspace(0, 1, 51)
curves = []
for li in range(n_l):
    a = torch.load(g.DATA / "acts" / f"L{li:02d}.pt")["a"][:4096].float()
    order = stats["top20_freq"][li].argsort(descending=True)
    sq = (a[:, order] ** 2)                       # [S, I] in hot order
    cum = sq.cumsum(1)
    tot = cum[:, -1:]
    errs = []
    for f in grid:
        k = int(round(f.item() * a.shape[1]))
        kept = cum[:, k - 1:k] if k > 0 else torch.zeros_like(tot)
        errs.append(((tot - kept).clamp_min(0) / tot).sqrt().mean().item())
    curves.append(errs)
curves = torch.tensor(curves)  # [L, 51]
out = {}
budgets = [float(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.21, 0.56, 0.90]
out_path = g.RESULTS / (sys.argv[2] if len(sys.argv) > 2 else "hot_alloc.json")
for budget in budgets:
    steps = int(round(budget * 50 * n_l))
    idx = torch.zeros(n_l, dtype=torch.long)
    for _ in range(steps):
        gain = torch.where(idx < 50, curves[torch.arange(n_l), idx] - curves[torch.arange(n_l), (idx + 1).clamp(max=50)], torch.tensor(-1.0))
        idx[gain.argmax()] += 1
    fr = (idx.float() / 50).tolist()
    out[str(budget)] = fr
    uni = curves[:, int(round(budget * 50))].mean().item()
    alloc = curves[torch.arange(n_l), idx].mean().item()
    print(f"budget {budget:.0%}: mean dropped-activation error uniform {uni:.3f} -> allocated {alloc:.3f}; "
          f"per-layer fraction min {min(fr):.2f} max {max(fr):.2f}; first/middle/last layers {fr[0]:.2f} / {fr[26]:.2f} / {fr[-1]:.2f}")
json.dump(out, open(out_path, "w"))
