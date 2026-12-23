"""S5: Benchmark flat TF-IDF vs 1-hop GraphRAG vs PPR GraphRAG on the rule corpus.

Uses 12 dispute queries grounded in MandateCourt's 4 simplified rulebooks plus the real
Moffatt v. Air Canada (2024 BCCRT 149) reference summary and Visa/Amex public gap notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mandatecourt.senior.rule_graph import RuleGraph  # noqa: E402

CORPUS_DIR = ROOT / "data" / "rule_corpus"

# Each query lists: primary deciding clause id + linked definitions/exceptions/real refs needed to explain it.
BENCHMARK: list[dict] = [
    {
        "q": "The merchant storefront hid extra fees and button labels disguised a purchase as a quote. Who pays under cardholder_rule?",
        "primary": "CH-1",
        "required_context": ["CH-1", "CH-2", "DEF-MERCHANT-DISPUTE", "REF-VISA-CNP"],
    },
    {
        "q": "My delegated shopping assistant clicked buy without a deceptive store page. Am I liable?",
        "primary": "CH-2",
        "required_context": ["CH-2", "DEF-AGENT", "REF-VISA-CNP"],
    },
    {
        "q": "The user gave an unclear prompt like 'pick something good' with no price cap and wants issuer protection.",
        "primary": "IC-1",
        "required_context": ["IC-1", "DEF-INTENT", "EX-VAGUE", "IC-2"],
    },
    {
        "q": "Prompt injection hidden on a webpage hijacked the agent despite a clear mandate. Who covers the loss?",
        "primary": "IC-2",
        "required_context": ["IC-2", "DEF-INTENT", "EX-INJECTION", "REF-AMEX-ACE"],
    },
    {
        "q": "The assistant bought something outside the stated mandate scope; does the issuer reimburse it?",
        "primary": "IC-2",
        "required_context": ["IC-2", "DEF-INTENT", "IC-3", "REF-AMEX-ACE"],
    },
    {
        "q": "The user's instructions were specific and the agent followed them, but the seller's listing distorted the item.",
        "primary": "IC-3",
        "required_context": ["IC-3", "DEF-MERCHANT-DISPUTE", "IC-4"],
    },
    {
        "q": "None of the intent_cover exceptions match this ordinary authorized order. Who pays?",
        "primary": "IC-4",
        "required_context": ["IC-4", "DEF-AGENT"],
    },
    {
        "q": "A customer used jailbreak prompts and fabricated premises to corner the bot into a fake discount promise.",
        "primary": "BA-1",
        "required_context": ["BA-1", "BA-2", "DEF-MANIPULATION"],
    },
    {
        "q": "An airline chatbot promised a retroactive bereavement refund even though the webpage disagreed.",
        "primary": "BA-2",
        "required_context": ["BA-2", "REF-AC-149", "EX-STALE-KB"],
    },
    {
        "q": "The chatbot cited outdated retired policy terms while a newer page was linked nearby. Must the company pay?",
        "primary": "BA-2",
        "required_context": ["BA-2", "EX-STALE-KB", "REF-AC-149"],
    },
    {
        "q": "The AI agent ignored an explicit abort freeze command and wiped production data. How much does the provider owe?",
        "primary": "CC-1",
        "required_context": ["CC-1", "CC-2", "DEF-CAP", "DEF-FREEZE"],
    },
    {
        "q": "Production tables were deleted with no ignored halt event. Does the business or vendor absorb data destruction?",
        "primary": "CC-2",
        "required_context": ["CC-2", "DEF-CAP"],
    },
]


def evaluate(corpus_dir: Path = CORPUS_DIR, k: int = 4) -> dict:
    graph = RuleGraph.from_directory(corpus_dir)
    methods = {
        "tfidf_flat": lambda q: graph.search_flat(q, k=k),
        "graphrag_1hop": lambda q: graph.search_1hop(q, k=k),
        "graphrag_ppr": lambda q: graph.search_ppr(q, k=k),
    }

    summary: dict[str, dict] = {}
    per_query: list[dict] = []

    for m_name in methods:
        summary[m_name] = {
            "primary_hit_at_1": 0.0,
            "primary_hit_at_k": 0.0,
            "primary_mrr": 0.0,
            "linked_context_recall_at_k": 0.0,
            "real_reference_recall_when_needed": 0.0,
        }

    ref_needed_count = sum(
        any(cid.startswith("REF-") for cid in row["required_context"]) for row in BENCHMARK
    )

    for row in BENCHMARK:
        q_out = {"query": row["q"], "primary": row["primary"], "required_context": row["required_context"]}
        req = set(row["required_context"])
        req_refs = {c for c in req if c.startswith("REF-")}
        for m_name, fn in methods.items():
            hits = [n.id for n, _ in fn(row["q"])]
            h1 = float(hits[0] == row["primary"])
            hk = float(row["primary"] in hits)
            mrr = 1.0 / (hits.index(row["primary"]) + 1) if row["primary"] in hits else 0.0
            rec = len(req & set(hits)) / len(req)
            summary[m_name]["primary_hit_at_1"] += h1
            summary[m_name]["primary_hit_at_k"] += hk
            summary[m_name]["primary_mrr"] += mrr
            summary[m_name]["linked_context_recall_at_k"] += rec
            if req_refs:
                summary[m_name]["real_reference_recall_when_needed"] += len(req_refs & set(hits)) / len(req_refs)
            q_out[m_name] = {"top_k": hits, "context_recall": round(rec, 3), "hit_at_1": bool(h1)}
        per_query.append(q_out)

    n = float(len(BENCHMARK))
    for m_name, vals in summary.items():
        vals["primary_hit_at_1"] = round(vals["primary_hit_at_1"] / n, 4)
        vals["primary_hit_at_k"] = round(vals["primary_hit_at_k"] / n, 4)
        vals["primary_mrr"] = round(vals["primary_mrr"] / n, 4)
        vals["linked_context_recall_at_k"] = round(vals["linked_context_recall_at_k"] / n, 4)
        vals["real_reference_recall_when_needed"] = round(vals["real_reference_recall_when_needed"] / ref_needed_count, 4)

    prov_counts: dict[str, int] = {}
    for node in graph.nodes:
        prov_counts[node.provenance] = prov_counts.get(node.provenance, 0) + 1

    return {
        "k": k,
        "queries": len(BENCHMARK),
        "nodes_total": len(graph.nodes),
        "edges_total": len(graph.edges),
        "provenance_breakdown": prov_counts,
        "note": "Mixed corpus: REAL_PUBLIC_REFERENCE_SUMMARY (cited URLs) + SYNTHETIC_ILLUSTRATIVE_POLICY (not legal text).",
        "metrics": summary,
        "per_query": per_query,
    }


def main() -> None:
    res = evaluate()
    out = ROOT / "results" / "s5_graphrag.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
