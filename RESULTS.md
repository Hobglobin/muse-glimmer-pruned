# Results

All measurements: Muse Glimmer 1.5 30B, batch 1, greedy decoding, December 2026.
GPU: NVIDIA RTX PRO 6000 Blackwell (96 GB). CPU: Xeon 6776P VM, 12 cores, ~105 GB/s RAM bandwidth.
HF experiments use the bf16 checkpoint; llama.cpp experiments use the official INT4 Q4_K GGUF and DFlash-2 drafter.
Raw data for every table is in [`results/`](results/).

## Summary

| Question | Answer |
|---|---|
| Does dense Glimmer have exploitable FFN activation sparsity? | **Yes.** With ideal per-token neuron selection (oracle), top-1 agreement with dense is 97.4% at 40% of neurons active and 93.2% at 20%. |
| Can a cheap router recover it? | **Partly.** A 32-expert linear router reaches 86.9% at 43.8% active: just above 85% overall, below it on math (84.1%) and code (81.9%). |
| Is sparse self-speculation faster than dense decoding? | **No, not in practice.** Measured 0.46–0.74× of dense in PyTorch. With launch overhead removed it projects to ~1.2×. |
| Can it compete with DFlash-2? | **No.** DFlash-2 is 4.5–5.3× faster than dense in llama.cpp; sparse self-speculation's ceiling is ~2.3× even with perfect agreement. |
| Does static pruning help anywhere? | **On 16 GB GPUs.** 10% pruning lets model + DFlash-2 run almost fully on the GPU: 2.0× faster decoding than the official model there, −1.2 points average accuracy. Released as [Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF](https://huggingface.co/sambit9238/Muse-Glimmer-1.5-30B-FFN-Pruned10-GGUF). 20% pruning collapses. |

## 1. Baselines (llama.cpp, Q4_K)

| Config | Decode, 128 tokens | Decode, 512 tokens | TTFT | vs dense |
|---|---:|---:|---:|---:|
| A: dense | 76.3 tok/s | 76.3 tok/s | 80 ms | 1.0× |
| B: DFlash-2 + dense | 343.6 tok/s | 406.7 tok/s | 82 ms | 4.5× / 5.3× |

B by workload (512 tokens): JSON 486 tok/s (68% of drafted tokens accepted), math 366 (46%), code 363 (44%).
Dense bf16 in HF transformers: 18.9 tok/s. DFlash-2 cannot run in HF: transformers' `muse_glimmer_assistant` is a
different drafter architecture.

> **Correction.** An earlier run of these baselines measured A at 35–37 tok/s and B at 244–271 tok/s (6.6–7.7×),
> probably because another job was sharing the GPU. The numbers above were re-measured on an idle GPU.
> The offload measurements in section 6 date from the same period. Treat them as indicative.

**Exactness.** Speculative decoding (B included) does not reproduce dense greedy output token-for-token: batched
verification and single-token decoding round differently, and the outputs diverge at near-ties between the top two
tokens. Exact identity would need batch-invariant kernels.

## 2. Activation sparsity

FFN activations profiled on 104,545 calibration tokens:
- GSM8K train;
- MBPP;
- HumanEval odd-numbered tasks;
- UltraChat;
- synthetic contract-obligation extraction.

Evaluation uses a disjoint set of 60 prompts.

Oracle per-token top-k (an upper bound; it saves no compute):

| Neurons active | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---:|---:|---:|---:|---:|---:|
| Top-1 agreement with dense | 99.7% (noise floor) | 99.6% | 99.0% | 97.4% | 93.2% | 87.2% |
| Perplexity change | 0 | +0.1% | +0.3% | +1.7% | +11.6% | +41.9% |

Middle layers (20–35) are the least sparse. Activity is spread out: the median neuron is among a token's top 20% on
only 14–20% of tokens. That limits any fixed "hot neuron" set.

## 3. Virtual experts and routers

The method:
- Neurons are grouped by balanced k-means on co-activation patterns, with 10% kept always on as a shared group.
- A linear router per layer picks experts per token; the model stays frozen.
- Weights are not reordered. Reordering is exact in fp32, but in bf16 it changes summation order and flips the top
  token at near-ties.

| Active fraction | 16 experts | 32 experts | 64 experts | Oracle |
|---:|---:|---:|---:|---:|
| ~21% | 73.6% | 75.0% | 76.3% | 93.2% (20%) |
| ~33% | 80.9% | 82.4% | 83.5% | |
| ~44% | 85.7% | 86.9% | 87.2% | 97.4% (40%) |
| ~55% | 88.8% | 89.5% | 90.1% | ~98.5% |
| ~78% | 93.8% | 94.6% | 94.7% | 99.6% (80%) |

**The router is not the bottleneck; the grouping is.** With 8 of 32 experts, the router captures 29.7% of the
activation mass, against 30.7% for the best possible 8 experts. Neurons that fire together end up in different
experts, and doubling the expert count gains only 0.3–1.3 points.

## 4. Sparse self-speculation

The sparse model (router-selected experts, Triton row-gather kernel) drafts k tokens. The dense model verifies them,
the longest matching prefix is kept, and the KV cache is rolled back.

| Config | Speed vs dense (same loop) | Tokens committed per cycle |
|---|---:|---:|
| 8 experts, k=2 | 0.74× | 2.63 |
| 16 experts, k=2 | 0.70× | 2.73 |
| 8 experts, k=8 | 0.46× | 5.45 |

**The kernel works; the Python launches don't.** The sparse FFN kernel is bandwidth-bound and reaches the ideal
speedup: 1.85× at 55% active, 2.50× at 40%, 4.62× at 20%. The end-to-end step is limited by kernel launches from
Python:

| Step | Wall time | GPU time | Kernel launches |
|---|---:|---:|---:|
| Dense | 64.3 ms | 43.9 ms | 8,554 |
| Sparse, 8 experts | 101.7 ms | 25.5 ms | 9,386 |
| Sparse, 16 experts | 98.5 ms | 31.7 ms | 9,386 |

Captured as a CUDA graph, wall time would approach GPU time, and the method projects to ~1.2× over dense.

## 5. Static pruning (released model)

**How the neurons were chosen:**
- Per-layer keep fractions come from a greedy allocation of a total budget, driven by how much activation the dropped
  neurons carry. Within each layer, the kept neurons are the ones most often in a token's top 20%.
- The released file removes the neurons:
  - per-layer FFN widths are rounded to multiples of 256;
  - gate and up rows are copied from the official Q4_K file;
  - `ffn_down` in pruned layers is re-quantized from bf16.

  See the [model card](model_card/README.md).

Task accuracy (Q4_K + DFlash-2, greedy; GSM8K test first 250, HumanEval even-numbered 82, synthetic extraction 100):

| | Official | 10% zeroed | **10% slim (released)** | 20% zeroed |
|---|---:|---:|---:|---:|
| GSM8K | 97.6% | 98.4% | 97.2% | 32.0% |
| HumanEval | 93.9% | 86.6% | 90.2% | 46.3% |
| JSON extraction | 100% | 99.0% | 99.0% | 0% |
| All 432 | 97.5% | 96.3% | 96.3% | 27.3% |
| Outputs looping to the token limit | 0.2% | 1.2% | 1.2% | 55.8% |
| DFlash-2 drafts accepted | 45.0% | 43.5% | 42.7% | 38.6% |

16 GB GPU (VRAM capped at 15.5 GiB, fewest FFN layers on the CPU that fit, 8 CPU threads, 8K context):

| Setup | FFN layers on CPU | Decode speed |
|---|---:|---:|
| Official, no drafter | 0 | 75.9 tok/s |
| Official + DFlash-2 (`-ub 64`) | 7 | 55.8 tok/s |
| **10% slim + DFlash-2 (`-ub 64`)** | **3** | **154.4 tok/s** |
| 10% slim, no drafter | 0 | 81.9 tok/s |

The small compute buffer slows prompt processing about 2.5×: time to first token for a 2K-token prompt goes from
0.51 s to 1.27 s, and for 6K tokens from 1.36 s to 3.58 s.

## 6. Offloaded models (indicative)

These runs used llama.cpp `-ot` with attention on the GPU and the FFNs of the last N layers in CPU RAM. Layer counts
came from a conservative memory estimate, so more layers were offloaded than necessary, and the GPU may have been
shared (see the correction in section 1). Section 5 supersedes the 16 GB row.

| VRAM | Dense (FFN layers on CPU) | DFlash-2 vs dense | Hot-neuron drafter vs dense (projected) |
|---|---:|---:|---:|
| 8 GB | 4.2 tok/s (41) | 1.83× | 1.90× |
| 12 GB | 7.0 tok/s (24) | 1.61× | 1.56× |
| 16 GB | 22.6 tok/s (6) | 1.15× | 1.21× |

**The CPU-side check is the limit.** A GPU-resident hot-neuron drafter agrees with dense 68.9% / 87.4% / 96.1% of the
time with 21% / 56% / 90% of neurons kept on the GPU. Adding router-selected cold experts from the CPU raises
agreement but costs more CPU time than it saves. Skipping the offloaded FFN layers instead gives 0.3–54% agreement.
Every lossless method here is limited by the dense verification that runs on the CPU.

## 7. What did not work, in one line each

- **Virtual experts + routers:** 87% agreement at 44% active, against 97% for ideal selection.
- **Sparse self-speculation:** slower than dense in practice, with a ~1.2× ceiling against DFlash-2's ~5×.
- **Hot-neuron drafter when offloaded:** roughly ties DFlash-2.
- **Routed cold experts from the CPU:** cost more than they save.
- **Skipping FFN layers:** unusable.
- **20% static pruning:** collapses to 27% accuracy.
- **Re-quantizing the official INT4 `ffn_down` after pruning:** adds ~6.5% weight error. The released file
  re-quantizes from bf16 instead.
