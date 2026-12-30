"""Rerun the agent's 324 trials, changing only where the question sits.

Run from the project root: python followup_question_placement/run.py
Reuses the trial generator, checkpoint and answer rule from agent_run_01/experiment.py.
"""
import csv, json, re, sys
from collections import Counter
from math import comb
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_run_01"))
from experiment import CHECKPOINT, make_trials, normalize

INSTRUCTION = "Answer the question using the facts below. "


def move_question(prompt):
    head, facts = prompt.split("\n")
    question = head.removeprefix(INSTRUCTION)
    return f"{INSTRUCTION.strip()}\n{facts}\n{question}"


def mcnemar(gain, loss):
    n = gain + loss
    return min(1, 2 * sum(comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n) if n else 1.0


tok = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, local_files_only=True).eval()
rows = []
for trial in make_trials():
    for layout in ("question_first", "question_last"):
        prompt = trial["prompt"] if layout == "question_first" else move_question(trial["prompt"])
        rows.append({**trial, "layout": layout, "prompt": prompt})
for start in range(0, len(rows), 18):
    batch = rows[start:start + 18]
    inputs = tok([r["prompt"] for r in batch], padding=True, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=12, do_sample=False, num_beams=1)
    for r, text in zip(batch, tok.batch_decode(out, skip_special_tokens=True)):
        name = re.search(r"Where does (\w+) live\?", r["prompt"]).group(1)
        last_city = re.findall(r"lives in (\w+)\.", r["prompt"])[-1]
        r["prediction"] = text
        r["correct"] = int(normalize(text) in {normalize(r["gold"]), normalize(f"{name} lives in {r['gold']}.")})
        r["named_last_city"] = int(bool(re.search(rf"\b{last_city}\b", text, re.I)))

with (HERE / "observations.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

old = list(csv.DictReader((HERE.parent / "agent_run_01/observations.csv").open(encoding="utf-8")))
first = [r for r in rows if r["layout"] == "question_first"]
summary = {"replies_identical_to_agent_run": sum(a["prediction"] == b["prediction"] for a, b in zip(old, first))}
for layout in ("question_first", "question_last"):
    g = [r for r in rows if r["layout"] == layout]
    ok = {(r["case"], r["position"]): r["correct"] for r in g}
    pairs = {}
    for a, b in ((1, 5), (9, 5), (9, 1)):
        gain = sum(ok[c, a] > ok[c, b] for c in range(1, 37))
        loss = sum(ok[c, a] < ok[c, b] for c in range(1, 37))
        pairs[f"{a}_vs_{b}"] = dict(gain=gain, loss=loss, p=mcnemar(gain, loss))
    early = [r for r in g if r["position"] < 9]
    summary[layout] = dict(correct_by_position=[sum(ok[c, p] for c in range(1, 37)) for p in range(1, 10)],
                           wrongly_named_last_city=sum(r["named_last_city"] for r in early), out_of=len(early),
                           paired=pairs, top_wrong=Counter(r["prediction"] for r in g if not r["correct"]).most_common(6))
(HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(rows[1]["prompt"])
print([(r["position"], r["gold"], r["prediction"]) for r in rows if r["layout"] == "question_last"][:18])
