"""16 GB GPU emulation: current setup vs 10% pruned, each with the fewest FFN layers offloaded that fits.

Usable VRAM on a 16 GB card is taken as CAP_MIB (16 GiB minus ~0.5 GiB for display/driver). For each config the
offload count starts from an estimate and grows until the measured process VRAM fits (for the pruned model, measured
minus the bytes a slim file would not hold, since the test file has the pruned neurons zeroed but still stored).
CPU side: 8 threads, as in bench_offload.py. Output: results/bench_16g.jsonl
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

BIN = g.ROOT / "third_party/llama.cpp/build/bin/llama-server"
GG = g.ROOT / "models/gguf"
PORT, N_LAYERS, CAP_MIB, THREADS = 8094, 52, 15872, 8
PRUNED_SAVING_MIB = 1111  # 10% of FFN bytes (0.1 * 52 * 0.224 GB) = 1.165 GB
FILES = {"cur": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "p10": "pruned-keep0.9-Q4_K.gguf",
         "slim": "Muse-Glimmer-1.5-30B-FFN-Pruned10-Q4_K.gguf"}


def vram():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def start(model, drafter, n_off, ctx, ub):
    cmd = [str(BIN), "-m", str(GG / FILES[model]), "-ngl", "999", "-fa", "on", "-c", str(ctx), "-ub", str(ub),
           "-np", "1", "--port", str(PORT), "--no-webui", "-t", str(THREADS)]
    if n_off:
        cmd += ["-ot", r"blk\.(" + "|".join(str(i) for i in range(N_LAYERS - n_off, N_LAYERS)) + r")\.ffn_.*=CPU"]
    if drafter:
        cmd += ["--model-draft", str(GG / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "--spec-type", "draft-dflash",
                "--spec-draft-n-max", "15", "-ngld", "999"]
    p = subprocess.Popen(cmd, stdout=open(g.ROOT / "logs/bench_16g_server.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            post({"prompt": "Hello", "n_predict": 16})
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError("server exited")
            time.sleep(1)
    raise RuntimeError("not ready")


def stop(p):
    p.terminate()
    p.wait()
    time.sleep(3)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g.MODEL_ID)
    prompts = g.load_prompts("eval")
    sel = [p for c in ("gsm8k", "code", "json") for p in [q for q in prompts if q["cat"] == c][:4]]
    base = vram()
    out = open(g.RESULTS / "bench_16g.jsonl", "a" if len(sys.argv) > 1 else "w")
    # name, model, drafter, ctx, ubatch, first offload guess
    configs = [("A current", "cur", False, 8192, 512, 0), ("B current", "cur", True, 8192, 512, 6),
               ("A pruned", "p10", False, 8192, 512, 0), ("B pruned", "p10", True, 8192, 512, 2),
               ("B pruned, 4K ctx, ubatch 128", "p10", True, 4096, 128, 0),
               ("B current, 4K ctx, ubatch 128", "cur", True, 4096, 128, 4),
               ("A slim", "slim", False, 8192, 512, 0), ("B slim", "slim", True, 8192, 512, 3),
               ("B slim, 4K ctx, ubatch 128", "slim", True, 4096, 128, 1),
               ("B slim, 4K ctx, ubatch 64", "slim", True, 4096, 64, 0),
               ("B slim, 8K ctx, ubatch 64", "slim", True, 8192, 64, 1),
               ("B slim, 16K ctx, ubatch 64", "slim", True, 16384, 64, 1),
               ("B current, 4K ctx, ubatch 64", "cur", True, 4096, 64, 5),
               ("B current, 8K ctx, ubatch 64", "cur", True, 8192, 64, 5)]
    only = sys.argv[1].split(";") if len(sys.argv) > 1 else None
    if only:
        configs = [c for c in configs if c[0] in only]
    for name, model, drafter, ctx, ub, n_off in configs:
        while True:
            p = start(model, drafter, n_off, ctx, ub)
            used = vram() - base
            eff = used - (PRUNED_SAVING_MIB if model == "p10" else 0)
            print(f"{name}: offload {n_off} FFN layers -> {used} MiB measured, {eff} MiB as a slim file", flush=True)
            if used > 40000:
                stop(p)
                raise SystemExit("another process is using the GPU; measurement invalid")
            if eff <= CAP_MIB or n_off >= N_LAYERS:
                break
            stop(p)
            n_off += 1
        toks = secs = dn = da = 0
        per = {}
        for q in sel:
            res = post({"prompt": g.encode(tok, q["prompt"]), "n_predict": 384, "temperature": 0, "top_k": 1, "cache_prompt": False})
            t = res["timings"]
            toks += t["predicted_n"]; secs += t["predicted_ms"] / 1000
            dn += t.get("draft_n") or 0; da += t.get("draft_n_accepted") or 0
            c = per.setdefault(q["cat"], [0, 0.0]); c[0] += t["predicted_n"]; c[1] += t["predicted_ms"] / 1000
        stop(p)
        row = {"name": name, "model": model, "drafter": drafter, "ctx": ctx, "ubatch": ub, "n_off": n_off,
               "vram_measured_mib": used, "vram_slim_mib": eff, "fits_fully": n_off == 0, "tok_s": toks / secs,
               "accept": da / dn if dn else None, "tok_s_by_cat": {k: v[0] / v[1] for k, v in per.items()}}
        print(json.dumps(row), flush=True)
        out.write(json.dumps(row) + "\n"); out.flush()


if __name__ == "__main__":
    main()
