"""Offloaded-model baselines in llama.cpp (laptop-class VRAM emulation).

Attention, norms and embeddings stay on the GPU; the FFN weights of the last N layers go to CPU RAM
(-ot override), which is the standard llama.cpp setup for models that do not fit in VRAM.
B must also hold the 1.87 GB DFlash-2 drafter in the same VRAM budget, so it offloads more layers.
CPU threads are limited to emulate a laptop (host RAM ~105 GB/s, laptop-like; host CPU compute is stronger
than a laptop's -> CPU-side batched verification is optimistic here, which favours B).

Outputs
  results/offload_runs.jsonl    per-run decode speed / acceptance per (budget, config)
  results/offload_batch.jsonl   forward time vs batch size 1..16 (verification cost) per budget
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer as g  # noqa: E402
from bench_llamacpp import BIN, GG, PORT, post  # noqa: E402
import urllib.request  # noqa: E402

N_LAYERS = 52
FFN_GB, NONFFN_GB, DRAFTER_GB, BUF_GB = 0.224, 4.02, 1.87, 1.5
BENCH = g.ROOT / "third_party/llama.cpp/build/bin/llama-bench"


def n_offload(budget_gb: float, drafter: bool) -> int:
    free = budget_gb - NONFFN_GB - BUF_GB - (DRAFTER_GB + 0.4 if drafter else 0)
    on_gpu = max(0, min(N_LAYERS, int(free / FFN_GB)))
    return N_LAYERS - on_gpu


def ot_arg(n_off: int) -> list[str]:
    if n_off == 0:
        return []
    layers = "|".join(str(i) for i in range(N_LAYERS - n_off, N_LAYERS))
    return ["-ot", rf"blk\.({layers})\.ffn_.*=CPU"]


def vram_used_mb() -> int:
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])


def start_server(n_off, drafter, threads, draft_n):
    cmd = [str(BIN), "-m", str(GG / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "-ngl", "999", "-fa", "on", "-c", "8192",
           "-np", "1", "--port", str(PORT), "--no-webui", "-t", str(threads), *ot_arg(n_off)]
    if drafter:
        cmd += ["--model-draft", str(GG / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "--spec-type", "draft-dflash",
                "--spec-draft-n-max", str(draft_n), "-ngld", "999"]
    log = open(g.ROOT / "logs/llama_server_offload.log", "a")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError("llama-server exited; see logs/llama_server_offload.log")
            time.sleep(1)
    p.kill()
    raise RuntimeError("server not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="8,12,16")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timing-prompts", type=int, default=2)
    ap.add_argument("--draft-n", type=int, default=15)
    args = ap.parse_args()

    tok = __import__("transformers").AutoTokenizer.from_pretrained(g.MODEL_ID)
    prompts = g.load_prompts("eval")
    cats = sorted({p["cat"] for p in prompts})
    sel = [i for c in cats for i in [j for j, p in enumerate(prompts) if p["cat"] == c][: args.timing_prompts]]
    meta = g.env_info()
    runs, batch_rows = [], []
    base_vram = vram_used_mb()

    for budget in map(float, args.budgets.split(",")):
        # verification cost: one forward over k tokens, same offload split as A
        n_off_a = n_offload(budget, False)
        out = subprocess.run([str(BENCH), "-m", str(GG / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "-ngl", "999", "-fa", "1",
                              "-t", str(args.threads), "-p", "1,2,4,8,16,32", "-n", "0", "-r", "3", "-o", "jsonl",
                              *ot_arg(n_off_a)], capture_output=True, text=True)
        for line in out.stdout.splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                k = r["n_prompt"]
                ms = r["avg_ns"] / 1e6
                batch_rows.append({"budget_gb": budget, "n_off": n_off_a, "k": k, "forward_ms": ms})
                print(f"[{budget:.0f} GB] forward over {k:2d} tokens: {ms:7.1f} ms", flush=True)
        if not batch_rows or batch_rows[-1]["budget_gb"] != budget:
            print(out.stderr[-2000:])

        for cfg in ("A", "B"):
            drafter = cfg == "B"
            n_off = n_offload(budget, drafter)
            p = start_server(n_off, drafter, args.threads, args.draft_n)
            vram = vram_used_mb() - base_vram
            try:
                for i in sel:
                    ids = g.encode(tok, prompts[i]["prompt"])
                    body = {"prompt": ids, "temperature": 0, "top_k": 1, "cache_prompt": False}
                    post("/completion", dict(body, n_predict=8))
                    for r in range(args.reps):
                        res = post("/completion", dict(body, n_predict=args.n_new, ignore_eos=True))
                        t = res["timings"]
                        row = {"budget_gb": budget, "cfg": cfg, "n_off": n_off, "vram_mb": vram, "i": i, "cat": prompts[i]["cat"],
                               "rep": r, "decode_tok_s": t["predicted_per_second"], "ttft_ms": t["prompt_ms"],
                               "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
                        runs.append(row)
                        print(f"[{budget:.0f} GB] {cfg} off={n_off:2d} vram={vram / 1024:4.1f}G p{i:02d} {row['decode_tok_s']:6.1f} tok/s "
                              + (f"accept {row['draft_accepted']}/{row['draft_n']}" if drafter else ""), flush=True)
            finally:
                p.terminate()
                p.wait()
            time.sleep(3)
    g.write_jsonl(g.RESULTS / "offload_runs.jsonl", [dict(r, meta=meta, threads=args.threads) for r in runs])
    g.write_jsonl(g.RESULTS / "offload_batch.jsonl", [dict(r, threads=args.threads) for r in batch_rows])


if __name__ == "__main__":
    main()
