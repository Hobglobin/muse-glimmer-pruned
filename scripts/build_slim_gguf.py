"""Write a slim GGUF with the pruned FFN neurons removed (not just zeroed).

Per-layer kept counts: the sensitivity allocation from results/prune_alloc.json, rounded to multiples of 256
(Q4_K block size along ffn_down's input dim) and adjusted so the total stays at the requested budget.
Kept neurons per layer: most frequently active on the calibration profile (same ranking as prune_gguf.py).
  ffn_gate / ffn_up : kept rows copied byte-for-byte (rows are independent Q4_K blocks)
  ffn_down          : layers that keep every neuron are copied byte-for-byte; in pruned layers the kept columns are
                      quantized to Q4_K (ggml_quantize_chunk) from the original bf16 weights. Re-quantizing the
                      official INT4 values instead adds ~6.5% relative error on top of them (measured).
  metadata          : muse-glimmer.feed_forward_length becomes a per-layer array (needs the loader patch in
                      patches/llama-cpp-muse-glimmer-per-layer-ffn.patch)

usage: build_slim_gguf.py <budget, e.g. 0.9> <out gguf>
"""
import ctypes, json, sys
from pathlib import Path
import numpy as np
import torch
import gguf
from gguf.quants import dequantize
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

from safetensors import safe_open
budget, out = sys.argv[1], Path(sys.argv[2])
SNAP = next((Path.home() / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots").iterdir())
IDX = json.load(open(SNAP / "model.safetensors.index.json"))["weight_map"]
SRC = g.ROOT / "models/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
ARCH, BLK, Q4K_BYTES = "muse-glimmer", 256, 144
lib = ctypes.CDLL(str(g.ROOT / "third_party/llama.cpp/build/bin/libggml-base.so"))
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_void_p]
Q4_K = int(gguf.GGMLQuantizationType.Q4_K)

# ---- per-layer kept counts (multiples of 256, total = budget) ----
stats = torch.load(g.RESULTS / "act_stats.pt")
n_l, n_i = stats["top20_freq"].shape
fr = np.array(json.load(open(g.RESULTS / "prune_alloc.json"))[budget])
target_units = int(round(float(budget) * n_l * n_i / BLK))
raw = fr * n_i / BLK
units = np.clip(np.round(raw), 1, n_i // BLK).astype(int)
while units.sum() != target_units:  # fix rounding drift on the layers with the largest residual
    res = raw - units
    if units.sum() < target_units:
        cand = np.where(units < n_i // BLK, res, -np.inf); units[cand.argmax()] += 1
    else:
        cand = np.where(units > 1, res, np.inf); units[cand.argmin()] -= 1
keep_n = (units * BLK).tolist()
keep = [stats["top20_freq"][li].argsort(descending=True)[:k].sort().values.numpy() for li, k in enumerate(keep_n)]

# ---- write ----
r = gguf.GGUFReader(SRC)
w = gguf.GGUFWriter(out, ARCH)
for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    val = f.contents()
    if f.name == f"{ARCH}.feed_forward_length":
        vt, sub, val = gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32, keep_n
    elif f.name == "general.name":
        val = f"Muse Glimmer 1.5 30B FFN-pruned {1 - float(budget):.0%} (unofficial)"
    w.add_key_value(f.name, val, vt, sub_type=sub)


def new_data(t):
    parts = t.name.split(".")
    if len(parts) == 4 and parts[2] in ("ffn_gate", "ffn_up"):
        return np.ascontiguousarray(t.data[keep[int(parts[1])]])
    if len(parts) == 4 and parts[2] == "ffn_down":
        li = int(parts[1])
        if keep_n[li] == n_i:
            return t.data
        key = [k for k in IDX if k.endswith(f"layers.{li}.mlp.down_proj.weight")][0]
        with safe_open(f"{SNAP}/{IDX[key]}", "pt") as f:
            src = np.ascontiguousarray(f.get_tensor(key)[:, torch.from_numpy(keep[li])].float().numpy())
        rows, k = src.shape
        dst = np.empty((rows, k // BLK * Q4K_BYTES), dtype=np.uint8)
        n = lib.ggml_quantize_chunk(Q4_K, src.ctypes.data, dst.ctypes.data, 0, rows, k, None)
        assert n == dst.nbytes
        back = dequantize(dst, gguf.GGMLQuantizationType.Q4_K)
        err = np.linalg.norm(back - src) / np.linalg.norm(src)
        print(f"layer {li:2d}: kept {k:5d}/{n_i} ({k / n_i:.0%}), ffn_down Q4_K error vs bf16 {err:.4f}", flush=True)
        return dst
    return t.data


def new_shape(t):
    parts = t.name.split(".")
    if len(parts) == 4 and parts[2] in ("ffn_gate", "ffn_up"):
        return (keep_n[int(parts[1])], t.data.shape[1])
    if len(parts) == 4 and parts[2] == "ffn_down":
        return (t.data.shape[0], keep_n[int(parts[1])] // BLK * Q4K_BYTES)
    return t.data.shape


for t in r.tensors:
    shp = new_shape(t)
    nbytes = int(np.prod(shp)) * t.data.dtype.itemsize
    w.add_tensor_info(t.name, shp, t.data.dtype, nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in r.tensors:
    w.write_tensor_data(new_data(t), tensor_endianess=r.endianess)
w.close()
json.dump({"budget": float(budget), "keep_n": keep_n, "keep": [k.tolist() for k in keep]},
          open(g.RESULTS / f"slim_keep_{budget}.json", "w"))
print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB); kept {sum(keep_n)} of {n_l * n_i} FFN neurons "
      f"({sum(keep_n) / (n_l * n_i):.1%}); per-layer kept {min(keep_n)}..{max(keep_n)}")
