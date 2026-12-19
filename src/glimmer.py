"""Model loading and shared helpers for Project Glimmer experiments."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
DRAFTER_ID = "meta-models/Muse-Glimmer-1.5-30B-assistant"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def load(n_layers: int | None = None, device: str = "cuda", attn: str = "sdpa"):
    """Load Glimmer in bf16. n_layers truncates the text stack (for smoke tests)."""
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    if n_layers is not None:
        tc = cfg.text_config
        tc.num_hidden_layers = n_layers
        for key in ("layer_types", "layer_rope_theta"):
            if isinstance(getattr(tc, key, None), list):
                setattr(tc, key, getattr(tc, key)[:n_layers])
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, config=cfg, dtype=torch.bfloat16, device_map=device, attn_implementation=attn
    )
    model.eval()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    return model, tok


def load_drafter(device: str = "cuda"):
    # The released drafter is a DFlash-2 checkpoint (DFlash2DraftModel: conv kernels, candidate selector).
    # transformers' muse_glimmer_assistant implements a different drafter: most weights load as UNEXPECTED
    # and the rest would be randomly initialized. Baseline B is therefore measured in llama.cpp only.
    raise NotImplementedError("DFlash-2 drafter is not supported by transformers; use scripts/bench_llamacpp.py for B")


def text_layers(model):
    return model.model.language_model.layers


def mlps(model):
    return [layer.mlp for layer in text_layers(model)]


def encode(tok, prompt: str, reasoning_effort: str = "low") -> list[int]:
    """Chat-format a single user prompt. Low reasoning effort keeps answers inside the token budget."""
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        tokenize=True,
    )
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def load_prompts(name: str) -> list[dict]:
    with open(DATA / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def env_info() -> dict:
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


class CudaTimer:
    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.ms = (time.perf_counter() - self.t0) * 1000
