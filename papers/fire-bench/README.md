# FIRE-Bench: a simplified, single-task implementation

A learning exercise based on *FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights*. FIRE-Bench gives an AI agent a research question, hides the published method and answer, and checks which published findings the agent's conclusion recovers.

This is **not a reproduction of the benchmark**. It covers one of the 30 core tasks, Lost in the Middle, with one agent run and claims matched by hand. The paper uses four agent setups, three runs per task and an automated judge, so scores here are not comparable with the paper's.

The published finding: accuracy is highest when the relevant document is at the start or end of the context, and lowest in the middle.

## Results

| Experiment | Model | First | Middle | Last |
|---|---|---|---|---|
| Agent's experiment, question before the facts | FLAN-T5-small | 11/36 | 3/36 | 30/36 |
| Same trials, question after the facts | FLAN-T5-small | 35/36 | 34/36 | 36/36 |
| Real questions, 20 documents | Gemini 3.5 Flash-Lite | 32/40 | 33/40 | 32/40 |
| Real questions, 20 documents (stopped early) | Gemini 3.1 Flash-Lite | 19/25 | 20/25 | 23/25 |

- The agent's conclusion matched both reference claims: 67% precision, 100% recall, 80% F1.
- Its result depended on the prompt. With the question first, the model named the last-listed city in 149 of the 288 trials where that was wrong. Moving the question to the end reduced this to 0 and nearly removed the position effect.
- The Gemini pilot found no evidence of a middle-position weakness. It is small and could miss a modest effect.

Gemini scores are hand-checked: replies meaning the same as the answer key were accepted, using the same rules at every position. The check was done by an AI assistant, not an independent reviewer. Automatic scores were 29, 28 and 28 of 40 for Gemini 3.5, and 15, 16 and 19 of 25 for Gemini 3.1. The rules are in `gemini_pilot/analyze.py`.

## Contents

| Path | What it is |
|---|---|
| `position_experiment.ipynb` | Introductory experiments with nine questions |
| `agent_task/question.md` | The only brief the research agent received |
| `agent_run_01/` | The agent's code, observations and conclusion |
| `agent_run_01_review.json`, `reviewed_claims.json` | Hand-matched claims |
| `score_claims.py` | Precision, recall and F1 from matched claims |
| `followup_question_placement/` | Rerun with the question moved |
| `gemini_pilot/` | Test on real questions with Gemini |

## Running it

Run these from this folder.

```bash
python score_claims.py agent_run_01_review.json
python gemini_pilot/analyze.py
```

Both use saved results and need only Python.

The FLAN-T5 scripts need `torch`, `transformers` and `sentencepiece`, plus a copy of `google/flan-t5-small` in a folder named `firebench-flan-t5-small` inside your system's temporary directory. Then run `python followup_question_placement/run.py`.

To rerun the Gemini pilot, set `GEMINI_API_KEY`. Then download the `gold_at_0`, `gold_at_9` and `gold_at_19` files from [the original dataset](https://github.com/nelson-liu/lost-in-the-middle/tree/main/qa_data/20_total_documents) into `gemini_pilot/data/` and run `python gemini_pilot/run.py`. Saved replies are reused, so move `replies.jsonl` first for a fresh run.
