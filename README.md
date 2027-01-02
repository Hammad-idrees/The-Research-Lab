# The-Research-Lab

Learning implementations of research papers. Each paper has its own folder under `papers/`, with the code, the results and an honest account of what was and wasn't reproduced.

| Paper | Venue | Implementation |
|---|---|---|
| [FIRE-Bench](https://proceedings.mlr.press/v306/wang26d.html) | ICML 2026 | [papers/fire-bench](papers/fire-bench/) |

## FIRE-Bench

**Paper:** [FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights](https://proceedings.mlr.press/v306/wang26d.html), Zhen Wang et al., ICML 2026

**Links:** [arXiv](https://arxiv.org/abs/2602.02905) · [project website](https://firebench.github.io) · [official code](https://github.com/maitrix-org/FIRE-Bench)

### About the paper

FIRE-Bench asks whether an AI agent can do real research. An agent receives a question from a published study, but not the study's method or answer. It must design an experiment, run it and write a conclusion, which is then compared with the published findings claim by claim. Across the benchmark's 30 core tasks, the best agent averaged an F1 score of only 46.7 out of 100.

### What we did in implementation

We built a simplified version of one task, based on [Lost in the Middle](https://arxiv.org/abs/2307.03172). That study found that language models answer best when the key information is at the start or end of the input, and worst when it is in the middle.

1. **Ran a research agent.** Given only the question, it designed and ran a 324-trial experiment on FLAN-T5-small.
2. **Scored its conclusion.** It recovered both published claims we checked, for 80% F1 with claims matched by hand.
3. **Tested whether the result holds up.** Moving the question from before the facts to after them nearly removed the effect.
4. **Tried newer models.** A small pilot with real questions and 20 documents found no evidence of a middle weakness in two Gemini models.

**Main lesson:** a conclusion can match a published finding and still depend on one detail of the prompt.

This is a learning exercise, not a full reproduction, so its scores are not comparable with the paper's. See the [full results and instructions](papers/fire-bench/).
