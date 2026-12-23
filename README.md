# MandateCourt: who pays when an AI makes a costly mistake?

A journalist asked an AI agent to *find* cheap eggs. It *bought* them, for $31.43. Who is at fault,
and who pays? MandateCourt treats those as two questions, because the answers often differ.

**Tables and charts below are simulated data.** We also evaluated on the public `Who&When` multi-agent failure dataset (184 real logs, see [S3](docs/S3_WHO_AND_WHEN.md)). No real commercial disputes, live LLM runs, or human-labelled S2 cases have been executed yet.

## Naming the main cause (10 seeds, 4,000 cases each, 95% interval)

| Method | Wrong purchase | False promise | Destructive action |
| --- | --- | --- | --- |
| Always blame the AI provider | 59.4% ± 0.6 | 28.2% ± 0.4 | 61.4% ± 0.6 |
| Most common cause | 56.1% ± 0.6 | 40.9% ± 0.9 | 57.3% ± 0.4 |
| Count red flags | 76.6% ± 0.4 | 57.8% ± 0.7 | 66.2% ± 0.6 |
| Bayes, no replay | 82.8% ± 0.8 | 57.4% ± 0.8 | 67.8% ± 0.6 |
| Gradient boosting | 84.9% ± 0.9 | 72.7% ± 1.5 | 78.5% ± 1.0 |
| **MandateCourt** | 91.1% ± 0.4 | 80.8% ± 0.6 | 88.7% ± 0.3 |

"Main cause" counts ties. All methods learn from the same 300 labelled cases.

![Naming the main cause](results/accuracy.png)

## What we found

- **The payer is often not the main cause.** Under the `intent_cover` rule this happens in 54% of wrong
  purchases, and under `cardholder_rule` in 47%. These figures depend on our simulated breach rates.
- **Replaying matters.** Bayes alone finds *what* went wrong. Adding the replay step finds what
  *mattered*, worth 8 to 23 points.
- **Asking a person pays off.** Sending doubtful cases to review cuts average cost by 16% to 32%
  when an error costs five times a review.
- **Smart replay budgets help.** Two-stage allocation cuts error by 8% to 12% for the same number of replays.

![Accuracy lost when a record is not kept](results/records.png)

## Where it fails

- **If the court misunderstands how the loss happens, it gets much worse.** Ignoring one factor costs
  12.0, 18.5, 9.4 points on average in the three worlds. We predicted under 10, so H3 failed.
- **On breach combinations never seen in training** the advantage shrinks, and in the false-promise
  world counting red flags does better:

| Method | Wrong purchase | False promise | Destructive action |
| --- | --- | --- | --- |
| Count red flags | 78.7% ± 2.5 | 55.0% ± 10.2 | 67.9% ± 5.1 |
| Gradient boosting | 80.0% ± 4.2 | 38.9% ± 5.2 | 68.9% ± 7.5 |
| **MandateCourt** | 86.9% ± 2.2 | 46.9% ± 7.3 | 80.9% ± 3.8 |

- The court and the simulator share assumptions (docs/DECISIONS.md, D5 and D6). Human-labelled cases
  are the next test.

## Run it

```
pip install -e ".[dev,agent]"
pytest -q                          # about 5 seconds
python experiments/run.py          # about 1 minute, rewrites results/results.json
```

Read next: [docs/ROADMAP.md](docs/ROADMAP.md), [docs/DECISIONS.md](docs/DECISIONS.md), [docs/HYPOTHESES.md](docs/HYPOTHESES.md), [TASKS_TO_COMPLETE.md](TASKS_TO_COMPLETE.md), and [PROGRESS.md](PROGRESS.md).

## Status & extensions

- **J1–J5 complete** (`storage.py`, `charts.py`, `case_text.py`, `llm_client.py`, `api.py`); full suite: `47 passed in 4.54s`.
- **S1 — LLM reader harness:** ready ([docs/S1_LLM_EVAL.md](docs/S1_LLM_EVAL.md)); live model runs awaiting API keys.
- **S2 — Blind human labelling:** 100-case (868-item) bundle + offline `labeller.html` + Cohen's kappa analyzer ready ([docs/S2_HUMAN_LABELLING.md](docs/S2_HUMAN_LABELLING.md)); awaiting 2 human annotators (`answer_key.json` gitignored).
- **S3 — Real `Who&When` benchmark (184 logs):** completed with LOOCV ([docs/S3_WHO_AND_WHEN.md](docs/S3_WHO_AND_WHEN.md)); `mandatecourt_shapley` reached `62.1%` (HC) / `51.6%` (AG), showed `+11.0` / `+16.1` pt overconfidence, and Chow abstention cut cost `39.1%` / `54.4%`.
- **S4 — Threat model & single-record blast radius:** exact offline audit done ([docs/S4_THREAT_MODEL.md](docs/S4_THREAT_MODEL.md)); live LLM attack runs awaiting API keys.
- **S5 — Mixed rule corpus & GraphRAG:** prototype benchmarked ([docs/S5_GRAPHRAG.md](docs/S5_GRAPHRAG.md)); 1-hop GraphRAG beat flat TF-IDF on Hit@1 (`66.7%` vs `58.3%`) and linked-context recall@4 (`78.5%` vs `69.4%`).

The rulebooks are simplified test policies, not legal advice.
