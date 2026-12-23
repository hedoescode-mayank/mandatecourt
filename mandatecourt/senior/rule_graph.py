"""Pure-NumPy GraphRAG retriever over structured rule documents.

Compares flat TF-IDF search against Personalized-PageRank (PPR) / 1-hop graph expansion across
typed legal edges (overrides, requires_definition, exception_detail, inspired_by). No external
vector DB or GPU required; follows DECISIONS.md D7.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "is", "are",
    "was", "were", "be", "as", "at", "from", "that", "this", "it", "its", "if", "when", "no",
    "not", "what", "who", "how", "does", "do", "can", "did", "under", "about", "into", "their",
})
EDGE_WEIGHTS = {
    "overrides": 1.0,
    "requires_definition": 0.9,
    "exception_detail": 0.85,
    "inspired_by": 0.75,
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class RuleNode:
    id: str
    kind: str
    rulebook: str
    title: str
    text: str
    provenance: str
    source_doc: str


class RuleGraph:
    def __init__(self, nodes: list[RuleNode], edges: list[tuple[str, str, str]]) -> None:
        self.nodes = nodes
        self.index = {n.id: i for i, n in enumerate(nodes)}
        self.edges = [(u, v, t) for u, v, t in edges if u in self.index and v in self.index]
        self._build_tfidf()
        self._build_transition()

    @classmethod
    def from_directory(cls, corpus_dir: Path) -> "RuleGraph":
        nodes: list[RuleNode] = []
        edges: list[tuple[str, str, str]] = []
        for path in sorted(corpus_dir.rglob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            prov = doc["provenance"]
            doc_id = doc["doc_id"]
            for raw in doc["nodes"]:
                nodes.append(RuleNode(
                    id=raw["id"],
                    kind=raw["kind"],
                    rulebook=raw.get("rulebook", "shared"),
                    title=raw["title"],
                    text=raw["text"],
                    provenance=prov,
                    source_doc=doc_id,
                ))
                for e in raw.get("edges", []):
                    edges.append((raw["id"], e["to"], e["type"]))
        return cls(nodes, edges)

    def _build_tfidf(self) -> None:
        docs_tok = [tokenize(f"{n.id} {n.title} {n.title} {n.text}") for n in self.nodes]
        vocab: dict[str, int] = {}
        df: Counter[str] = Counter()
        for toks in docs_tok:
            for t in set(toks):
                df[t] += 1
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab
        n_docs = len(docs_tok)
        self.idf = np.array([math.log((1 + n_docs) / (1 + df[t])) + 1.0 for t in vocab], dtype=float)
        mat = np.zeros((n_docs, len(vocab)), dtype=float)
        for i, toks in enumerate(docs_tok):
            for t, c in Counter(toks).items():
                mat[i, vocab[t]] = (1.0 + math.log(c)) * self.idf[vocab[t]]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.tfidf = np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0)

    def _build_transition(self) -> None:
        n = len(self.nodes)
        adj = np.zeros((n, n), dtype=float)
        for u, v, etype in self.edges:
            i, j = self.index[u], self.index[v]
            w = EDGE_WEIGHTS.get(etype, 0.5)
            # Bidirectional with slight preference along outgoing citation direction.
            adj[i, j] += w
            adj[j, i] += 0.55 * w
        row_sum = adj.sum(axis=1, keepdims=True)
        self.adj = adj
        self.trans = np.divide(adj, row_sum, out=np.zeros_like(adj), where=row_sum > 0)

    def _query_scores(self, query: str) -> np.ndarray:
        toks = tokenize(query)
        vec = np.zeros(len(self.vocab), dtype=float)
        for t, c in Counter(toks).items():
            if t in self.vocab:
                vec[self.vocab[t]] = (1.0 + math.log(c)) * self.idf[self.vocab[t]]
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return np.zeros(len(self.nodes), dtype=float)
        return self.tfidf @ (vec / norm)

    def search_flat(self, query: str, k: int = 4) -> list[tuple[RuleNode, float]]:
        scores = self._query_scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.nodes[i], float(scores[i])) for i in order]

    def search_1hop(self, query: str, k: int = 4, seed_k: int = 2, alpha: float = 0.45) -> list[tuple[RuleNode, float]]:
        base = self._query_scores(query)
        seed_idx = np.argsort(-base, kind="stable")[:seed_k]
        seed = np.zeros_like(base)
        seed[seed_idx] = base[seed_idx]
        spread = seed @ self.trans
        final = (1.0 - alpha) * base + alpha * spread
        order = np.argsort(-final, kind="stable")[:k]
        return [(self.nodes[i], float(final[i])) for i in order]

    def search_ppr(self, query: str, k: int = 4, damping: float = 0.50, steps: int = 12) -> list[tuple[RuleNode, float]]:
        base = self._query_scores(query)
        total = float(base.sum())
        if total <= 0.0:
            return [(self.nodes[i], 0.0) for i in range(min(k, len(self.nodes)))]
        seed = base / total
        rank = seed.copy()
        for _ in range(steps):
            rank = (1.0 - damping) * seed + damping * (rank @ self.trans)
        order = np.argsort(-rank, kind="stable")[:k]
        return [(self.nodes[i], float(rank[i])) for i in order]

    def neighbors(self, node_id: str) -> list[tuple[str, str]]:
        return [(v, t) for u, v, t in self.edges if u == node_id]
