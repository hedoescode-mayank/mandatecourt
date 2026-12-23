# Remaining work

Completed components: core causal engine, LLM guard layer, SQLite storage, charts, synthetic record texts, OpenAI-compatible client, FastAPI wrapper, S3 (`Who&When` benchmark), S4 offline blast-radius audit, and S5 mixed rule corpus + GraphRAG prototype.

## Still open (require external access or human effort)

| ID | Work | Why it is open |
| --- | --- | --- |
| S1 | Run `experiments/s1_llm_reader.py` on one open and one commercial model | Needs live API endpoints/keys (read via `--api-key-env`) |
| S2 | Two people label the 100-case blind bundle in `data/s2_human_labels/labeller.html` | Requires real human labels, not AI labels |
| S4 | Run `experiments/s4_prompt_injection.py --mode live` on real models | Needs live API endpoints/keys |
| S5 | Replace illustrative policies in `data/rule_corpus/synthetic_policies/` with real contract/network rules | Requires real policy documents |

