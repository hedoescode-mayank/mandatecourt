"""The court: records in, two-part verdict out.

Everything reduces to one matrix product, posterior @ table, because expected fault,
expected payment and the chance of being right are all averages over states.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evidence import Beliefs, posterior
from .fault import fault_table, main_cause, shares
from .rules import RULEBOOKS, payment_table
from .worlds import PARTIES, World


@dataclass
class Ruling:
    fault: np.ndarray            # (cases, parties) expected fault shares
    cause: np.ndarray            # (cases,) party most likely to be the main cause
    confidence: np.ndarray       # (cases,) P(cause is right | records)
    abstain: np.ndarray          # (cases,) send to a person
    posterior: np.ndarray


def review_threshold(cost_review: float, cost_error: float) -> float:
    """Chow's rule. Deciding costs (1 - confidence) * cost_error, asking costs cost_review,
    so decide only when confidence >= 1 - cost_review / cost_error."""
    if not 0 <= cost_review <= cost_error or cost_error <= 0:
        raise ValueError("need 0 <= cost_review <= cost_error and cost_error > 0")
    return 1 - cost_review / cost_error


def judge(world: World, beliefs: Beliefs, signal, loss_share=None,
          cost_review: float = 1.0, cost_error: float = 5.0) -> Ruling:
    post = posterior(world, beliefs, signal, loss_share)
    table = fault_table(world, beliefs.loss)
    right = post @ main_cause(table)                      # P(party is a main cause)
    confidence = right.max(1)
    return Ruling(post @ shares(table), right.argmax(1), confidence,
                  confidence < review_threshold(cost_review, cost_error), post)


def explain(world: World, ruling: Ruling, i: int, rulebook: str) -> dict:
    """One case as plain data. The LLM may reword this but must not change it."""
    pay, clause = payment_table(world, rulebook)
    clauses = RULEBOOKS[world.name][rulebook]
    by_clause = np.bincount(clause, weights=ruling.posterior[i], minlength=len(clauses))
    best = int(by_clause.argmax())
    breach = ruling.posterior[i] @ world.states
    return {
        "world": world.name,
        "decision": "send_to_person" if ruling.abstain[i] else "decide",
        "main_cause": PARTIES[ruling.cause[i]],
        "confidence": round(float(ruling.confidence[i]), 3),
        "fault": {p: round(float(x), 3) for p, x in zip(PARTIES, ruling.fault[i])},
        "breaches": {f.name: round(float(p), 3) for f, p in zip(world.factors, breach)},
        "rulebook": rulebook,
        "clause": clauses[best].id,
        "clause_text": clauses[best].text,
        "clause_probability": round(float(by_clause[best]), 3),
        "pays": clauses[best].pays,
    }


def safeguard_plan(world: World, prior: np.ndarray, value: float, cost: np.ndarray):
    """Best set of safeguards, by exact search done as one matrix product.

    A safeguard forces one factor to 0. Applying set G to state a gives a & ~G, so the
    expected loss of every plan is a lookup and an average. Returns (plan, total cost of
    every plan) with plan as a list of factor names.
    """
    masks = np.arange(1 << world.k)
    after = world.loss[masks[None] & ~masks[:, None]]      # (plans, states)
    total = value * (after @ prior) + world.states @ np.asarray(cost, float)
    best = int(total.argmin())
    return [f.name for i, f in enumerate(world.factors) if best >> i & 1], total
