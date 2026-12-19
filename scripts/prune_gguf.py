"""Static FFN pruning baked into a copy of the Q4_K GGUF.

Per-layer kept fractions come from scripts/hot_alloc.py (sensitivity-allocated, same total budget); within a layer
the kept neurons are the most frequently active ones (top-20% frequency on the calibration profile).
Pruned neurons get their ffn_gate and ffn_up rows zeroed. A Q4_K block with d = dmin = 0 dequantizes to exactly 0,
so gate = up = 0 and the neuron contributes nothing. The weights are still read, so this measures quality and
speculative acceptance, not the speed of a smaller model.

usage: prune_gguf.py <alloc json> <budget> <out gguf>
"""
import json, shutil, sys
from pathlib import Path
import torch
from gguf import GGUFReader
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

alloc_path, budget, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
fr = json.load(open(alloc_path))[budget]
stats = torch.load(g.RESULTS / "act_stats.pt")
src = g.ROOT / "models/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
if not out.exists():
    shutil.copyfile(src, out)
r = GGUFReader(out, mode="r+")
T = {t.name: t for t in r.tensors}
n_i = stats["top20_freq"].shape[1]
masks, n_pruned = {}, 0
for li, f in enumerate(fr):
    order = stats["top20_freq"][li].argsort(descending=True)
    drop = order[int(round(f * n_i)):].sort().values.numpy()
    masks[li] = drop
    n_pruned += len(drop)
    for name in ("ffn_gate", "ffn_up"):
        t = T[f"blk.{li}.{name}.weight"]
        assert t.data.shape[0] == n_i
        t.data[drop] = 0
r.data.flush()
torch.save({"budget": float(budget), "fractions": fr, "dropped": {k: torch.from_numpy(v) for k, v in masks.items()}},
           g.RESULTS / f"prune_masks_{budget}.pt")
print(f"{out.name}: pruned {n_pruned} of {n_i * len(fr)} FFN neurons ({n_pruned / (n_i * len(fr)):.1%}); "
      f"per-layer kept min {min(fr):.2f} max {max(fr):.2f}")
