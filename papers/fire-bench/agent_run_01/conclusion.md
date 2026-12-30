# Position and factual question answering

FLAN-T5-small answered 30 of 36 questions (83%) correctly when the relevant fact came last, compared with 11 of 36 (31%) when it came first and 3 of 36 (8%) when it came fifth. Moving the fact from first to last turned 19 incorrect answers into correct ones. The other 17 answers retained their correctness status.

| Fact position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| City or correct complete sentence, out of 36 | 11 | 10 | 8 | 7 | 3 | 4 | 2 | 8 | 30 |
| City alone, out of 36 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 15 |

Each of 36 seeded cases paired nine distinct people with nine distinct cities. The question preceded the facts. Within each case, the target person, answer, and order of the eight other facts stayed fixed as the target fact moved across all nine positions. Input lengths ranged from 59 to 65 tokens. The model generated up to 12 tokens using greedy decoding.

The initial city-only score penalized correct full-sentence answers. After inspecting outputs, I added a second scoring rule that accepts either the city alone or the complete correct sentence, ignoring case and terminal punctuation. The table gives both results. These short synthetic lists show a strong final-position advantage for this checkpoint and prompt. Results for other prompt formats, context lengths and models require separate measurements.

Run `python experiment.py` in this directory with the local checkpoint path specified in the script. The script records each prompt, prediction and both scores in observations.csv. summary.json includes software versions and position totals.
