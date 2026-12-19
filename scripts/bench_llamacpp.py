"""llama.cpp baselines on the Q4_K GGUF (same prompt token ids as the HF runs).

  A-q4  dense Q4_K
  B-q4  DFlash-2 drafter (Q4_K) -> dense Q4_K   (vendor-recommended production setup)
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

BIN = g.ROOT / "third_party/llama.cpp/build/bin/llama-server"
GG = g.ROOT / "models/gguf"
PORT = 8091


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def server(draft: bool, draft_n: int):
    cmd = [str(BIN), "-m", str(GG / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "-ngl", "999", "-fa", "on",
           "-c", "8192", "-np", "1", "--port", str(PORT), "--no-webui"]
    if draft:
        cmd += ["--model-draft", str(GG / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "--spec-type", "draft-dflash",
                "--spec-draft-n-max", str(draft_n), "-ngld", "999"]
    log = open(g.ROOT / f"logs/llama_server_{'B' if draft else 'A'}.log", "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError("llama-server exited; see logs/")
            time.sleep(1)
    p.kill()
    raise RuntimeError("llama-server not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="A-q4,B-q4")
    ap.add_argument("--timing-prompts", type=int, default=2)
    ap.add_argument("--lens", default="128:5,512:3")
    ap.add_argument("--draft-n", type=int, default=15)
    args = ap.parse_args()

    _, tok = None, __import__("transformers").AutoTokenizer.from_pretrained(g.MODEL_ID)
    prompts = g.load_prompts("eval")
    cats = sorted({p["cat"] for p in prompts})
    sel = [i for c in cats for i in [j for j, p in enumerate(prompts) if p["cat"] == c][: args.timing_prompts]]
    lens = [tuple(map(int, s.split(":"))) for s in args.lens.split(",")]
    meta = g.env_info()

    for cfg in args.configs.split(","):
        p = server(cfg.startswith("B"), args.draft_n)
        rows = []
        try:
            for i in sel:
                ids = g.encode(tok, prompts[i]["prompt"])
                body = {"prompt": ids, "temperature": 0, "top_k": 1, "cache_prompt": False, "return_tokens": True}
                post("/completion", dict(body, n_predict=16))  # warm-up
                for n_new, reps in lens:
                    for r in range(reps):
                        res = post("/completion", dict(body, n_predict=n_new, ignore_eos=True))
                        t = res["timings"]
                        row = {"cfg": cfg, "i": i, "cat": prompts[i]["cat"], "n_new": n_new, "rep": r,
                               "ttft_ms": t["prompt_ms"], "decode_tok_s": t["predicted_per_second"],
                               "e2e_tok_s": t["predicted_n"] / (t["prompt_ms"] + t["predicted_ms"]) * 1000,
                               "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                               "out_ids": res.get("tokens")}
                        rows.append(row)
                        acc = f"accept {row['draft_accepted']}/{row['draft_n']}" if row["draft_n"] else ""
                        print(f"{cfg} p{i:02d} n={n_new} r{r} decode {row['decode_tok_s']:6.1f} tok/s ttft {row['ttft_ms']:6.1f} ms {acc}", flush=True)
        finally:
            p.terminate()
            p.wait()
        g.write_jsonl(g.RESULTS / f"baseline_{cfg}.jsonl", [dict(r, meta=meta) for r in rows])


if __name__ == "__main__":
    main()
