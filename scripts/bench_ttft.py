"""Time to first token (prompt processing) on the 16 GB setups: official Q4_K without drafter vs the slim pruned model
+ DFlash-2 with the small compute buffer (-ub 64) needed to fit. Output: results/bench_ttft.jsonl"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_16g as b  # noqa: E402

CONFIGS = [("official, no drafter, ub 512", "cur", False, 8192, 512, 0),
           ("slim + DFlash-2, ub 64 (recommended)", "slim", True, 8192, 64, 3),
           ("slim + DFlash-2, ub 128", "slim", True, 8192, 128, 4)]
LENS, REPS = (512, 2048, 6144), 3
rng = random.Random(0)
prompts = {n: [rng.randrange(1000, 150000) for _ in range(n)] for n in LENS}
out = open(b.g.RESULTS / "bench_ttft.jsonl", "w")
base = b.vram()
for name, model, drafter, ctx, ub, n_off in CONFIGS:
    p = b.start(model, drafter, n_off, ctx, ub)
    used = b.vram() - base
    try:
        for n in LENS:
            ms = sorted(b.post({"prompt": prompts[n], "n_predict": 1, "cache_prompt": False})["timings"]["prompt_ms"]
                        for _ in range(REPS))
            row = {"name": name, "n_off": n_off, "ub": ub, "vram_mib": used, "prompt_tokens": n, "ttft_ms": ms[REPS // 2]}
            print(json.dumps(row), flush=True)
            out.write(json.dumps(row) + "\n")
    finally:
        b.stop(p)
