"""Task accuracy + DFlash-2 acceptance for a (possibly pruned) Q4_K GGUF, all on the GPU.

Runs llama-server with the DFlash-2 drafter (B configuration) and greedy decoding on:
  gsm8k  GSM8K test[:N]                          exact match of the final number
  code   HumanEval, even task ids (odd ids were calibration data)   pass@1, tests run in a subprocess
  json   synthetic contract-obligation extraction, seed 3 (calib used 2, eval prompts 1)   all 7 fields correct
Writes results/task_<name>.jsonl (one row per item: correctness, output ids, timings, draft acceptance).

usage: task_eval.py <name> <gguf> [--n-gsm 250] [--n-json 100]
"""
import argparse, json, random, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402
from build_prompts import COMPANIES, ITEMS, CLAUSES  # noqa: E402

BIN = g.ROOT / "third_party/llama.cpp/build/bin/llama-server"
DRAFT = g.ROOT / "models/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
PORT = 8092
MAX_NEW = {"gsm8k": 1024, "code": 1024, "json": 384}


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def server(gguf, name):
    cmd = [str(BIN), "-m", str(gguf), "-ngl", "999", "-fa", "on", "-c", "8192", "-np", "1", "--port", str(PORT),
           "--no-webui", "--model-draft", str(DRAFT), "--spec-type", "draft-dflash", "--spec-draft-n-max", "15",
           "-ngld", "999"]
    p = subprocess.Popen(cmd, stdout=open(g.ROOT / f"logs/task_server_{name}.log", "w"), stderr=subprocess.STDOUT)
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


def json_item(rng):
    """Same generator as build_prompts.json_prompt, also returning the ground truth."""
    a, b = rng.sample(COMPANIES, 2)
    item, clause = rng.choice(ITEMS), rng.choice(CLAUSES)
    days, value = rng.choice([7, 10, 14, 21, 28, 30]), rng.randrange(50, 5000) * 1000
    cl = f"{rng.randint(2, 30)}.{rng.randint(1, 9)}"
    date = f"{rng.randint(1, 28)} {rng.choice(['March', 'June', 'September', 'November'])} 2026"
    pct = rng.choice([5, 10, 15])
    text = (f"Under Clause {cl} of the subcontract dated {date}, {a} (the Subcontractor) shall {clause} to "
            f"{b} (the Contractor) within {days} days of the instruction relating to the {item} package, valued at "
            f"GBP {value:,}. Failure to comply entitles the Contractor to withhold {pct}% of the next payment.")
    prompt = ("Extract the obligation from this contract text as JSON with keys: obligor, obligee, action, deadline_days, "
              "package, contract_value_gbp, remedy. Output only JSON.\n\n" + text)
    return prompt, {"obligor": a, "obligee": b, "action": clause, "deadline_days": days, "package": item,
                    "contract_value_gbp": value, "pct": pct}


def items(n_gsm, n_json):
    out = []
    for r in load_dataset("openai/gsm8k", "main", split="test").select(range(n_gsm)):
        out.append({"cat": "gsm8k", "prompt": r["question"] + "\n\nEnd with a final line of the form 'Answer: <number>'.",
                    "gold": r["answer"].split("####")[-1].strip().replace(",", "")})
    he = load_dataset("openai/openai_humaneval", split="test")
    for i in range(0, len(he), 2):
        r = he[i]
        out.append({"cat": "code", "prompt": "Complete this Python function:\n\n" + r["prompt"],
                    "gold": {"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"], "task_id": r["task_id"]}})
    rng = random.Random(3)
    for _ in range(n_json):
        p, truth = json_item(rng)
        out.append({"cat": "json", "prompt": p, "gold": truth})
    return out


def final_answer(text):
    return text.split("to=user<|message|>")[-1].split("<|eot|>")[0]


def num(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").replace("£", "").strip())
    except ValueError:
        return None


def grade_gsm(ans, gold):
    m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", ans)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", ans)
    v = num(m[-1]) if m else None
    return v is not None and abs(v - float(gold)) < 1e-6


def grade_code(ans, gold, tmp):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", ans, re.S)
    code = max(blocks, key=len) if blocks else ans
    if f"def {gold['entry_point']}" not in code:
        code = gold["prompt"] + code
    prog = code + "\n\n" + gold["test"] + f"\n\ncheck({gold['entry_point']})\n"
    f = Path(tmp) / "prog.py"
    f.write_text(prog)
    try:
        r = subprocess.run([sys.executable, "-I", str(f)], cwd=tmp, capture_output=True, timeout=15)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def grade_json(ans, gold):
    s = ans.strip()
    m = re.search(r"\{.*\}", s, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict):
        return False, {}
    low = lambda x: str(x).lower()  # noqa: E731
    f = {"obligor": low(d.get("obligor", "")).strip() == gold["obligor"].lower(),
         "obligee": low(d.get("obligee", "")).strip() == gold["obligee"].lower(),
         "action": gold["action"].lower() in low(d.get("action", "")),
         "deadline_days": num(d.get("deadline_days")) == gold["deadline_days"],
         "package": gold["package"].lower() in low(d.get("package", "")),
         "contract_value_gbp": num(d.get("contract_value_gbp")) == gold["contract_value_gbp"],
         "remedy": f"{gold['pct']}%" in low(d.get("remedy", "")).replace(" %", "%") or f"{gold['pct']} percent" in low(d.get("remedy", ""))}
    return all(f.values()), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("gguf")
    ap.add_argument("--n-gsm", type=int, default=250)
    ap.add_argument("--n-json", type=int, default=100)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(g.MODEL_ID)
    its = items(args.n_gsm, args.n_json)
    out_path = g.RESULTS / f"task_{args.name}.jsonl"
    done = {(json.loads(l)["cat"], json.loads(l)["k"]) for l in open(out_path)} if out_path.exists() else set()
    p = server(args.gguf, args.name)
    tmp = tempfile.mkdtemp(prefix="humaneval_")
    try:
        fo = open(out_path, "a")
        cnt = {}
        for it in its:
            k = cnt[it["cat"]] = cnt.get(it["cat"], -1) + 1
            if (it["cat"], k) in done:
                continue
            ids = g.encode(tok, it["prompt"])
            res = post({"prompt": ids, "n_predict": MAX_NEW[it["cat"]], "temperature": 0, "top_k": 1,
                        "cache_prompt": False, "return_tokens": True})
            out_ids = res.get("tokens") or []
            ans = final_answer(tok.decode(out_ids, skip_special_tokens=False))
            fields = None
            if it["cat"] == "gsm8k":
                ok = grade_gsm(ans, it["gold"])
            elif it["cat"] == "code":
                ok = grade_code(ans, it["gold"], tmp)
            else:
                ok, fields = grade_json(ans, it["gold"])
            t = res["timings"]
            fo.write(json.dumps({"model": args.name, "cat": it["cat"], "k": k, "ok": ok, "fields": fields,
                                 "n_out": t["predicted_n"], "decode_tok_s": t["predicted_per_second"],
                                 "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                                 "truncated": t["predicted_n"] >= MAX_NEW[it["cat"]], "out_ids": out_ids}) + "\n")
            fo.flush()
    finally:
        p.terminate()
        p.wait()


if __name__ == "__main__":
    main()
