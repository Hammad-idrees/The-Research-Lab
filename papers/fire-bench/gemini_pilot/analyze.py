"""Summarize saved replies: automatic score plus a hand-check. Makes no API requests.

ACCEPTED lists replies judged to mean the same as the answer key. The same pattern
applies to every model and position. Judged by Claude, not by an independent reviewer.
"""
import json, re, sys
from math import comb
from pathlib import Path
sys.dont_write_bytecode = True
from run import CONDITIONS, HERE, MODELS, is_correct, summarize

ACCEPTED = {102: r"bonhomme", 379: r"tetraphosphorus decaoxide", 653: r"3\.5 million", 895: r"blue law",
            1139: r"gutenberg", 1718: r"nusaybah", 1728: r"lincoln park, san francisco", 2069: r"^fbr",
            2413: r"vaskania", 2418: r"georgia and auburn"}
R = [json.loads(l) for l in (HERE / "replies.jsonl").open(encoding="utf-8")]
summary = summarize(HERE / "replies.jsonl")
for m in MODELS:
    ok = {(r["id"], r["condition"]): is_correct(r["reply"], r["answers"]) or
          bool(r["id"] in ACCEPTED and re.search(ACCEPTED[r["id"]], r["reply"], re.I)) for r in R if r["model"] == m}
    full = [i for i in {i for i, _ in ok} if all((i, c) in ok for c in CONDITIONS)]
    h = {"correct": {c: sum(ok[i, c] for i in full) for c in CONDITIONS}}
    for a, b in (("first", "middle"), ("last", "middle"), ("first", "last"), ("middle", "no_documents")):
        g = sum(ok[i, a] > ok[i, b] for i in full); l = sum(ok[i, a] < ok[i, b] for i in full); n = g + l
        h[f"{a}_vs_{b}"] = dict(gain=g, loss=l, p=round(min(1, 2*sum(comb(n, k) for k in range(min(g, l)+1))/2**n), 4) if n else 1)
    summary[m]["hand_checked"] = h
    summary[m]["replies_saved"] = sum(r["model"] == m for r in R)
(HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=1))