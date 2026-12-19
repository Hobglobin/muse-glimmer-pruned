# Glimmer sparsity experiments

Code and data from a research sprint on speeding up inference of the dense
[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) model with FFN activation
sparsity, speculative decoding and static pruning.

- **Findings:** [RESULTS.md](RESULTS.md).
- **Released model:** [Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF](https://huggingface.co/sambit9238/Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF)
  ([model card](model_card/README.md)). It is 10% FFN-pruned and about 2× faster on 16 GB GPUs when combined with
  the official DFlash-2 drafter.

This is an independent project, not affiliated with or endorsed by Meta.

## What's here

| Path | Contents |
|---|---|
| `src/glimmer.py` | model loading, prompt encoding, shared helpers |
| `src/sparse.py` | sparse FFN execution modes: oracle, router, static hot set, gather |
| `src/sparse_kernels.py` | Triton row-gather sparse SwiGLU kernel |
| `scripts/` | one script per experiment (see below) |
| `run_pipeline.sh` | resumable pipeline for the HF experiments |
| `patches/` | llama.cpp loader patch for per-layer FFN widths (needed by the pruned GGUF) |
| `results/` | raw results (JSONL) behind every table in RESULTS.md, plus `act_stats.pt` (activation profile) |
| `model_card/` | the Hugging Face model card |

## Setup

Requirements:
- an NVIDIA GPU (the bf16 experiments need ~65 GB of VRAM; the llama.cpp ones 16–24 GB);
- Python 3.12;
- a llama.cpp build with Muse Glimmer 1.5 and DFlash-2 support.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# llama.cpp: build with Muse Glimmer 1.5 + DFlash-2 support, following the official getting-started guide:
#   https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md
# (we used commit e922afc6e with PRs #35153 and #35154 merged), into third_party/llama.cpp, then:
git -C third_party/llama.cpp apply ../../patches/llama-cpp-muse-glimmer-per-layer-ffn.patch
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DGGML_CUDA=ON && cmake --build third_party/llama.cpp/build -j
pip install -e third_party/llama.cpp/gguf-py
# models
hf download meta-models/Muse-Glimmer-1.5-30B
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --local-dir models/gguf
```

## Reproducing

**Prompt sets.** These are rebuilt from public datasets, so `data/` isn't included:
```bash
python scripts/build_prompts.py
```

**Sparsity research (HF bf16).** Covers baselines, profiling, oracle, routers and self-speculation:
```bash
./run_pipeline.sh                 # resumable; logs in logs/, results in results/
python scripts/bench_llamacpp.py  # llama.cpp baselines A (dense) and B (DFlash-2)
python scripts/bench_offload.py   # offloaded A/B at 8/12/16 GB
python scripts/diag_step_time.py  # wall time vs GPU time for the sparse draft step
```

**Static pruning and the released model.** The activation profile (`results/act_stats.pt`) and the per-layer keep
fractions (`results/prune_alloc.json`) are included, so the pruning steps run without re-profiling.
`hot_alloc.py` recomputes the fractions, but it needs the raw activation samples from `scripts/profile_acts.py`.
```bash
python scripts/hot_alloc.py 0.9,0.8 prune_alloc.json                      # optional: recompute keep fractions
python scripts/prune_gguf.py results/prune_alloc.json 0.9 models/gguf/pruned-keep0.9-Q4_K.gguf  # zeroed copy
python scripts/build_slim_gguf.py 0.9 models/gguf/Muse-Glimmer-1.5-30B-FFN-Pruned10-Q4_K.gguf   # released file
python scripts/task_eval.py dense models/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf               # accuracy + acceptance
python scripts/task_eval.py slim  models/gguf/Muse-Glimmer-1.5-30B-FFN-Pruned10-Q4_K.gguf
python scripts/summarize_prune.py
python scripts/bench_16g.py       # 16 GB emulation (VRAM-capped offload search)
python scripts/bench_ttft.py      # time to first token
```

`bench_16g.py` emulates a 16 GB card on a larger GPU: for each setup it offloads the fewest FFN layers that keep
the process under 15.5 GiB. Absolute speeds on a real 16 GB card will be lower.

## License

Code: Apache 2.0 ([LICENSE](LICENSE)). The model weights are covered by the original model's license and
[usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
