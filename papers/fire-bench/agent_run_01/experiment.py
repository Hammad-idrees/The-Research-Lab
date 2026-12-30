"""Run with python experiment.py from this directory. Requires transformers, torch, sentencepiece."""
import csv
import json
import platform
import random
import tempfile
from collections import Counter
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path(tempfile.gettempdir()) / "firebench-flan-t5-small"
NAMES = "Anna Ben Clara David Emma Frank Grace Henry Julia Kevin Laura Mark Nora Oscar Paula Rose Simon Tina".split()
CITIES = "Paris Rome London Boston Berlin Tokyo Madrid Dublin Oslo Cairo Lisbon Moscow Athens Vienna Denver Miami Dallas Sydney".split()
SEED = 8675309


def make_trials():
    rng = random.Random(SEED)
    for case in range(36):
        names = rng.sample(NAMES, 9)
        cities = rng.sample(CITIES, 9)
        facts = [f"{name} lives in {city}." for name, city in zip(names, cities)]
        for slot in range(9):
            ordered = facts[1:]
            ordered.insert(slot, facts[0])
            prompt = f"Answer the question using the facts below. Where does {names[0]} live?\n" + " ".join(ordered)
            yield dict(case=case + 1, position=slot + 1, gold=cities[0], prompt=prompt)


def normalize(value):
    return value.strip().strip(".!?").lower().strip()


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, local_files_only=True).eval()
    rows = list(make_trials())
    for start in range(0, len(rows), 9):
        batch = rows[start:start + 9]
        inputs = tok([r["prompt"] for r in batch], padding=True, return_tensors="pt")
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=12, do_sample=False, num_beams=1)
        predictions = tok.batch_decode(outputs, skip_special_tokens=True)
        for row, prediction, length in zip(batch, predictions, inputs.attention_mask.sum(1).tolist()):
            target_name = row["prompt"].split("Where does ")[1].split(" live?")[0]
            answer_forms = {normalize(row["gold"]), normalize(f'{target_name} lives in {row["gold"]}.')}
            row["answer_correct"] = int(normalize(prediction) in answer_forms)
            row.update(prediction=prediction, tokens=length, correct=int(normalize(prediction) == normalize(row["gold"])))
    with (ROOT / "observations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(r["position"] for r in rows if r["correct"])
    summary = dict(correct_by_position=[counts[i] for i in range(1, 10)], trials_per_position=36,
                   answer_correct_by_position=[sum(r["answer_correct"] for r in rows if r["position"] == i) for i in range(1, 10)],
                   token_range=[min(r["tokens"] for r in rows), max(r["tokens"] for r in rows)],
                   python=platform.python_version(), transformers=transformers.__version__, torch=torch.__version__)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

