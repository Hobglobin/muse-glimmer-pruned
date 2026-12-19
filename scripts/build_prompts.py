"""Build disjoint calibration and evaluation prompt sets.

eval:  GSM8K test, HumanEval (even task ids), JSON extraction (seed 1)
calib: GSM8K train, MBPP, UltraChat, HumanEval (odd task ids), JSON extraction (seed 2)
"""
import random
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402

N_EVAL = 20  # per category
N_CAL = {"gsm8k": 120, "mbpp": 100, "chat": 140, "code": 40, "json": 60}

COMPANIES = ["Northbridge Civil", "Kestrel Build Group", "Halden & Rowe", "Tidewater Infrastructure", "Brightline Joinery",
             "Ashcombe Developments", "Granite Peak Contractors", "Sorrel Engineering"]
ITEMS = ["structural steel", "precast concrete panels", "curtain wall glazing", "MEP rough-in", "roofing membrane",
         "site drainage", "fire stopping", "lift installation"]
CLAUSES = ["submit shop drawings", "provide a performance bond", "maintain insurance cover", "deliver a programme update",
           "notify of delays", "issue a payment application", "complete defects rectification"]


def json_prompt(rng: random.Random) -> str:
    a, b = rng.sample(COMPANIES, 2)
    item, clause = rng.choice(ITEMS), rng.choice(CLAUSES)
    days, value = rng.choice([7, 10, 14, 21, 28, 30]), rng.randrange(50, 5000) * 1000
    text = (f"Under Clause {rng.randint(2, 30)}.{rng.randint(1, 9)} of the subcontract dated {rng.randint(1, 28)} "
            f"{rng.choice(['March', 'June', 'September', 'November'])} 2026, {a} (the Subcontractor) shall {clause} to "
            f"{b} (the Contractor) within {days} days of the instruction relating to the {item} package, valued at "
            f"GBP {value:,}. Failure to comply entitles the Contractor to withhold {rng.choice([5, 10, 15])}% of the next payment.")
    return ("Extract the obligation from this contract text as JSON with keys: obligor, obligee, action, deadline_days, "
            "package, contract_value_gbp, remedy. Output only JSON.\n\n" + text)


def main():
    ev, cal = [], []
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    he = load_dataset("openai/openai_humaneval", split="test")
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=0).select(range(2000))

    ev += [{"cat": "gsm8k", "prompt": gsm_test[i]["question"]} for i in range(N_EVAL)]
    ev += [{"cat": "code", "prompt": "Complete this Python function:\n\n" + he[i]["prompt"]} for i in range(0, 2 * N_EVAL, 2)]
    rng = random.Random(1)
    ev += [{"cat": "json", "prompt": json_prompt(rng)} for _ in range(N_EVAL)]

    cal += [{"cat": "gsm8k", "prompt": gsm_train[i]["question"]} for i in range(N_CAL["gsm8k"])]
    cal += [{"cat": "code", "prompt": f"{mbpp[i]['text']} Write a Python function." } for i in range(N_CAL["mbpp"])]
    cal += [{"cat": "code", "prompt": "Complete this Python function:\n\n" + he[i]["prompt"]} for i in range(1, 2 * N_CAL["code"], 2)]
    cal += [{"cat": "chat", "prompt": r["prompt"]} for r in chat.select(range(N_CAL["chat"]))]
    rng = random.Random(2)
    cal += [{"cat": "json", "prompt": json_prompt(rng)} for _ in range(N_CAL["json"])]

    ev_set = {r["prompt"] for r in ev}
    assert not any(r["prompt"] in ev_set for r in cal), "calibration/eval overlap"
    g.write_jsonl(g.DATA / "eval.jsonl", ev)
    g.write_jsonl(g.DATA / "calib.jsonl", cal)
    print(f"eval={len(ev)} calib={len(cal)}")


if __name__ == "__main__":
    main()
