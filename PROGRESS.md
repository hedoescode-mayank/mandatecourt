# Progress

| Date | Task | Result | Tests | Time taken |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Core: worlds, fault, replay, evidence, rules, court | Done | 27 passed | - |
| 2026-12-23 | Full experiment, 10 seeds | Done, 5 of 6 hypotheses held | - | 58 s |
| 2026-12-23 | LLM layer | Done with a fake model only. No real model has been run | 34 passed | - |
| 2026-12-23 | J1 (`junior/storage.py`) | Done | 1 passed, 7 deselected | 0.18 s |
| 2026-12-23 | J2 (`junior/charts.py`) | Done, saved `results/accuracy.png` and `results/records.png`, linked in `README.md` | 2 passed, 6 deselected | 3.16 s |
| 2026-12-23 | J3 (`junior/case_text.py`) | Done, 4 distinct sentences per factor/value, no code-name leaks | 3 passed, 5 deselected | 0.13 s |
| 2026-12-23 | J4 (`junior/llm_client.py`) | Done, stdlib `urllib.request`, 1/2/4s retries on 429/5xx | 1 passed, 7 deselected | 0.69 s |
| 2026-12-23 | J5 (`junior/api.py`) | Done, `/health`, `/worlds`, `/rule` with 404/422 validation | 1 passed, 7 deselected | 0.35 s |
| 2026-12-23 | Full test suite (core, agent, J1–J5) | Done, all core, agent, and J1–J5 tests passing | 42 passed | 2.93 s |
| 2026-12-23 | S1 (`experiments/s1_llm_reader.py`) | Harness ready, `mock_self_test` verified; live LLM run awaiting API key/endpoint | covered in `test_senior.py` | - |
| 2026-12-23 | S2 (`experiments/s2_human_label.py`) | Blind 100-case (868-item) bundle + offline HTML labeller + kappa analyzer ready; awaiting 2 humans | covered in `test_senior.py` | - |
| 2026-12-23 | S3 (`experiments/s3_who_and_when.py`) | Done on real `Who&When` (184 logs, LOOCV): `mandatecourt_shapley` 62.1% HC / 51.6% AG (overconfident +11.0 / +16.1 pts, abstain cuts cost 39.1% / 54.4%) | covered in `test_senior.py` | - |
| 2026-12-23 | S4 (`experiments/s4_prompt_injection.py`) | Threat model + guards + exact single-record blast radius done (live LLM attacks awaiting key/endpoint) | covered in `test_senior.py` | - |
| 2026-12-23 | S5 (`mandatecourt/senior/rule_graph.py`, `experiments/s5_graphrag.py`) | Mixed corpus (3 real summaries + 19 synthetic policies) + GraphRAG benchmark: 1-hop Hit@1 66.7% vs TF-IDF 58.3%, recall@4 78.5% vs 69.4% | covered in `test_senior.py` | - |
| 2026-12-23 | Full test suite (core, agent, J1–J5, S1–S5) | Done | 47 passed | 4.54 s |

## Questions and problems

None yet.
