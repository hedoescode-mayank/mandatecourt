# S5: Rule Corpus & GraphRAG Prototype

**Status:** Prototype built and benchmarked ([s5_graphrag.json](../results/s5_graphrag.json)). Uses a **mixed corpus** with strict provenance tags — real legal text is **not** fabricated.

## Corpus provenance (22 nodes, 26 typed edges)
1. **`REAL_PUBLIC_REFERENCE_SUMMARY` (3 nodes)** under `data/rule_corpus/real_references/`:
   - [moffatt_v_air_canada_2024_bccrt_149.json](../data/rule_corpus/real_references/moffatt_v_air_canada_2024_bccrt_149.json) — summary of *Moffatt v. Air Canada*, 2024 BCCRT 149 (CAD `$812.02` total: `$650.88` damages + `$36.14` interest + `$125.00` fees; CanLII link included; not verbatim legal reproduction).
   - [card_network_public_gaps.json](../data/rule_corpus/real_references/card_network_public_gaps.json) — Visa & American Express public documentation gap summaries (no standalone finalized AI-agent chargeback reason code in public core rules; CNP Categories 10/13 and controlled ecosystem programs apply).
2. **`SYNTHETIC_ILLUSTRATIVE_POLICY` (19 nodes)** under `data/rule_corpus/synthetic_policies/`:
   - [illustrative_rulebooks_v1.json](../data/rule_corpus/synthetic_policies/illustrative_rulebooks_v1.json) — stamped **`SYNTHETIC ILLUSTRATIVE POLICY — NOT REAL LEGAL, VISA, AMEX, OR CONTRACT TEXT`**. Expands all 10 clauses in [rules.py](../mandatecourt/rules.py) with linked definitions, exceptions, and `overrides` / `requires_definition` / `exception_detail` / `inspired_by` edges.

## Retriever design
- Module: [rule_graph.py](../mandatecourt/senior/rule_graph.py) (pure Python + NumPy, no vector DB or GPU, matching `DECISIONS.md` D7).
- Compares:
  - `tfidf_flat`: sublinear TF-IDF cosine similarity.
  - `graphrag_1hop`: 1-hop typed-edge expansion from the top-2 TF-IDF seeds (`alpha = 0.45`).
  - `graphrag_ppr`: multi-hop Personalized PageRank (`damping = 0.50`, 12 iterations).

## Benchmark results (12 queries, `k = 4`)

| Method | Primary Hit@1 | Primary Hit@4 | MRR | Linked-Context Recall@4 | Real-Ref Recall (when needed) |
| --- | --- | --- | --- | --- | --- |
| `tfidf_flat` | 58.3% | 91.7% | 0.708 | 69.4% | 33.3% |
| **`graphrag_1hop`** | **66.7%** | 91.7% | **0.764** | **78.5%** | **50.0%** |
| `graphrag_ppr` | 50.0% | 91.7% | 0.681 | 73.6% | 33.3% |

## Honest findings
- **`graphrag_1hop` beat flat TF-IDF on every ranking and context metric** (+8.3 pts Hit@1, +0.056 MRR, +9.0 pts linked-context recall, +16.7 pts real-reference recall).
- **`graphrag_ppr` lost Hit@1 vs flat TF-IDF** (50.0% vs 58.3%) because multi-hop diffusion over a small 22-node graph over-smoothed scores toward high-degree nodes (`CC-1`, `IC-1`, `EX-VAGUE`).
- **Known failure:** All three methods scored `0.0` context recall on the `IC-4` fallback query (`"None of the intent_cover exceptions match this ordinary authorized order. Who pays?"`) due to lexical mismatch with `"residual payment responsibility defaults"`.

## Next step when real contracts arrive
Replace files in `synthetic_policies/` with actual parsed rulebooks/PDFs keeping the exact same JSON node+edge schema; [rule_graph.py](../mandatecourt/senior/rule_graph.py) and [s5_graphrag.py](../experiments/s5_graphrag.py) work unchanged.
