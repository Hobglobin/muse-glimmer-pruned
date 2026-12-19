---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
tags:
- gguf
- llama.cpp
- pruning
- speculative-decoding
- dflash
---

# Muse Glimmer 1.5 30B, FFN-pruned 10% (GGUF, Q4_K)

> **Unofficial, experimental research release.** This is a modified version of
> [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), derived from the
> official [Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) Q4_K file.
> It is not made, reviewed or endorsed by Meta. Use of the model remains subject to the original
> [license](LICENSE) and [usage policy](USAGE_POLICY.md).

10% of the feed-forward (FFN) neurons are removed, chosen from activation statistics. The file shrinks from
15.7 GB to 14.5 GB. That is just enough for the model **and** the official DFlash-2 drafter to run almost entirely
on a **16 GB GPU**, which roughly doubles generation speed there. The cost is a small, partly non-significant
accuracy drop, mostly on code.

**Use it if** you run Glimmer 1.5 on a 16 GB GPU. **Don't use it if** your GPU has 20 GB or more. There the official file and
drafter already fit, and this model is the same speed with slightly lower quality.

## What changes compared with the official Q4_K GGUF

### Speed on a 16 GB GPU (measured)

VRAM capped at 15.5 GiB (16 GiB minus ~0.5 GiB for display and driver). Each setup offloads the fewest FFN layers
to the CPU (8 threads) that make it fit. Greedy decoding, 12 prompts (math, code, JSON extraction), up to 384 new
tokens.

| Setup on a 16 GB GPU | Context | FFN layers on CPU | Decode speed | vs official, no drafter |
|---|---:|---:|---:|---:|
| Official Q4_K, no drafter | 8K | 0 | 75.9 tok/s | 1.00× |
| Official Q4_K + DFlash-2 | 8K | 7 | 55.8 tok/s | 0.74× |
| **This model + DFlash-2** | **8K** | **3** | **154.4 tok/s** | **2.03×** |
| This model + DFlash-2 | 4K | 2 | 169.0 tok/s | 2.23× |
| This model + DFlash-2 | 16K | 5 | 125.0 tok/s | 1.65× |
| This model, no drafter | 8K | 0 | 81.9 tok/s | 1.08× |

On a 16 GB card, the official model cannot use DFlash-2 to any benefit. The drafter pushes 7 FFN layers onto the CPU, and
that costs more than drafting saves. With 10% pruning only 3 small layers stay on the CPU, so the drafter's speedup
mostly survives.

### Time to first token on a 16 GB GPU (measured)

The small compute buffer (`-ub 64`) needed to fit the drafter makes prompt processing about 2.5× slower:

| Prompt length | Official, no drafter | This model + DFlash-2 (`-ub 64`) |
|---:|---:|---:|
| 512 tokens | 0.14 s | 0.33 s |
| 2,048 tokens | 0.51 s | 1.27 s |
| 6,144 tokens | 1.36 s | 3.58 s |

The faster decoding makes up for this once the answer is longer than about **110 tokens** for a 2K-token prompt, or
about **330 tokens** for a 6K-token prompt. For short answers to long prompts (classification, yes/no, short extraction
from long documents), the official file without a drafter is faster overall. `-ub 128` with one more layer on the CPU
cuts time to first token by about 20%; its decode speed was not measured.

### Which GPUs this is for

16 GB cards commonly available (check your exact model's memory size):

| Type | Cards |
|---|---|
| NVIDIA desktop | RTX 5060 Ti 16 GB, RTX 5070 Ti, RTX 5080, RTX 4060 Ti 16 GB, RTX 4070 Ti Super, RTX 4080 / 4080 Super |
| NVIDIA laptop | RTX 5080 Laptop, RTX 4090 Laptop, RTX 3080 Ti Laptop |
| AMD | RX 9070 / 9070 XT, RX 9060 XT 16 GB, RX 7800 XT, RX 7900 GRE, RX 7600 XT |
| Intel | Arc A770 16 GB, Arc Pro B50 |
| Workstation / data centre | RTX 2000 Ada, RTX PRO 2000 Blackwell, RTX A4000, Tesla T4 |

Only NVIDIA (CUDA) was tested. DFlash-2 and the loader patch should work on other llama.cpp back ends, but
speed there is unknown. Cards with 20 GB or more (RTX 4000 Ada, RX 7900 XT, RTX 3090 / 4090, RX 7900 XTX and
up) fit the official model and drafter without pruning.

### Everything else

| | Official Q4_K | This model | Change |
|---|---:|---:|---:|
| File size | 15.69 GB | 14.52 GB | −1.17 GB (−7.5%) |
| FFN neurons | 1,038,336 | 934,400 | −10.0% |
| DFlash-2 draft acceptance | 45.0% | 42.7% | −2.3 points |
| Decode speed with drafter, model fully on a large GPU | 354 tok/s | 352 tok/s | no change |

### Accuracy (measured; Q4_K + DFlash-2, greedy)

| Task | Official Q4_K | This model | Change (95% CI) |
|---|---:|---:|---:|
| GSM8K (test, first 250) | 97.6% | 97.2% | −0.4 (−1.2, +0.0) |
| HumanEval (82 even-numbered tasks) | 93.9% | 90.2% | −3.7 (−9.8, +2.4) |
| Contract-obligation JSON extraction (100, synthetic) | 100% | 99.0% | −1.0 (−3.0, +0.0) |
| **All 432 items** | **97.5%** | **96.3%** | **−1.2 (−2.5, +0.0)** |
| Outputs that loop until the token limit | 0.2% | 1.2% (6.1% on code) | |

Only 5% of outputs are token-identical to the official model. It behaves like a slightly different model, not a
lossless compression.

## How to run it

1. **Build llama.cpp with Muse Glimmer 1.5 and DFlash-2 support**, following the official
   [Getting Started guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md).
2. **Apply [`llama-cpp-muse-glimmer-per-layer-ffn.patch`](llama-cpp-muse-glimmer-per-layer-ffn.patch).**
   Pruned layers have different FFN widths. Without this 3-line change, stock llama.cpp refuses to load the file.
   ```bash
   git apply llama-cpp-muse-glimmer-per-layer-ffn.patch && cmake --build build -j --target llama-server
   ```
3. **Download the DFlash-2 drafter** (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) from the
   [official GGUF repo](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).
4. **Run** (the 16 GB, 8K-context setup measured above):
   ```bash
   llama-server -m Muse-Glimmer-1.5-30B-FFN-Pruned10-Q4_K.gguf -ngl 999 -fa on -c 8192 -ub 64 \
     -ot "blk\.(49|50|51)\.ffn_.*=CPU" \
     --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash \
     --spec-draft-n-max 15 -ngld 999
   ```
   - `-ub 64` shrinks the compute buffer so the model and drafter fit, but makes prompt processing about 2.5×
     slower (see time to first token above).
   - If your card has more free memory, drop layers from the `-ot` list. If it has less, add more.

## How it was made

Code, raw results and reproduction steps: [github.com/Hobglobin/muse-glimmer-pruned](https://github.com/Hobglobin/muse-glimmer-pruned).

1. **Profile.** FFN activations were recorded on 104,545 tokens of calibration text: GSM8K train, MBPP, UltraChat,
   odd-numbered HumanEval tasks and synthetic contract extraction. None of these overlap the evaluation sets above.
2. **Allocate.** For each layer and keep fraction, we measured how much of the layer's activation the dropped neurons
   carry. A greedy search then spread a 10% total cut across layers, cutting where it costs least. The result is very
   uneven:
   - 43 of 52 layers are untouched;
   - layers 0, 2 and 45–50 keep 18–62% of their neurons, and layer 1 keeps 99%;
   - widths were rounded to multiples of 256 to fit Q4_K blocks.

   [`kept_neurons.json`](kept_neurons.json) lists the kept neurons for every layer.
3. **Select.** Within each layer, the kept neurons are the ones most often in a token's top 20% by activation
   magnitude.
4. **Rebuild.**
   - `ffn_gate` and `ffn_up` rows of kept neurons are copied byte-for-byte from the official Q4_K file.
   - In the 9 pruned layers, `ffn_down` is quantized to Q4_K from the original bf16 weights. Re-quantizing the
     official INT4 values added about 6.5% weight error, so we didn't use them.
   - Unpruned layers are byte-identical to the official file.
   - `feed_forward_length` becomes a per-layer array.

No weights were trained or fine-tuned.

## What we tried that did not work

All tests used the same model and evaluation sets.

| Approach | Result |
|---|---|
| **Virtual experts + trained routers** (MoEfication-style: neurons clustered into 16/32/64 experts per layer, a linear router picks experts per token) | 87% top-1 agreement with dense at 44% of neurons active. Ideal per-token selection reaches 97% at 40%, so the clustering, not the router, is the bottleneck. Math (84%) and code (82%) stay below the 85% target. |
| **Sparse self-speculation** (the sparse model drafts, the dense model verifies) | 0.46–0.74× the speed of plain dense decoding in PyTorch: kernel launch overhead outweighed the 42% FFN compute saved. Even with that removed, the ceiling is ~1.2×, against DFlash-2's 4.5–5.3× (llama.cpp, model fully on the GPU). |
| **GPU-resident hot-neuron drafter** for partly offloaded models (draft with only the neurons kept on the GPU) | Projected 1.2–1.9×, roughly a tie with DFlash-2 in the same memory. Fetching routed "cold" experts from the CPU did not pay off. |
| **Skipping whole FFN layers** | 0.3–54% top-1 agreement. Unusable. |
| **20% static pruning** (same method as this model) | Accuracy collapsed from 97.5% to 27.3%; 56% of answers looped until the token limit. There is a cliff between 10% and 20%. |

DFlash-2 is hard to beat whenever the whole model fits on the GPU. Pruning helps only where it brings the model
plus drafter under a memory limit.

## Limitations

- **Narrow evaluation.** Tested only on math, Python code and one synthetic extraction format, with greedy
  decoding. Untested: long context (>16K), tool calling, non-English text, vision input, sampling at temperature
  above 0, and domains far from the calibration data. Quality there may drop more than shown.
- **Safety behaviour was not evaluated.** Removing neurons can weaken refusals and other safety tuning in ways
  task accuracy does not show. Test it on your own safety and refusal cases before any user-facing deployment.
- **Code is the weak spot.** −3.7 points on HumanEval, and 6% of code answers loop.
- **Speed figures come from a stand-in setup.** They were measured on an RTX PRO 6000 Blackwell with VRAM limited to 16 GB
  by offloading, and a Xeon 6776P (AMX) on the CPU side. Real 16 GB cards have less memory bandwidth and weaker
  CPUs, so absolute tokens/s will be lower. The relative gain should hold, but has not been measured on one.
- **Not upstream.** The file needs the loader patch, and the vision projector (`mmproj`) was not tested with it.

## Files

| File | |
|---|---|
| `Muse-Glimmer-1.5-30B-FFN-Pruned10-Q4_K.gguf` | the pruned model (14.5 GB) |
| `llama-cpp-muse-glimmer-per-layer-ffn.patch` | loader patch for per-layer FFN widths |
| `kept_neurons.json` | kept neuron indices per layer |
| `LICENSE`, `USAGE_POLICY.md` | from the original model |

Source code and experiment data: [github.com/Hobglobin/muse-glimmer-pruned](https://github.com/Hobglobin/muse-glimmer-pruned).
