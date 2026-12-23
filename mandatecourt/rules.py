"""Who pays. Payment is a separate question from fault.

Each rulebook is an ordered list of clauses; the first clause that matches decides.
These are SIMPLIFIED TEST POLICIES inspired by public rules and cases. They are not
the real rule texts and not legal advice. See docs/DECISIONS.md, D4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .worlds import PARTIES, World

PAYERS = PARTIES + ("card_issuer",)


@dataclass(frozen=True)
class Clause:
    id: str
    when: Callable[[dict[str, np.ndarray]], np.ndarray]
    pays: dict[str, float]
    text: str


def _always(f):
    return np.ones_like(next(iter(f.values())))


RULEBOOKS: dict[str, dict[str, tuple[Clause, ...]]] = {
    "wrong_purchase": {
        "cardholder_rule": (
            Clause("CH-1", lambda f: f["misleading"], {"tool": 1.0},
                   "A misleading listing goes through an ordinary merchant dispute."),
            Clause("CH-2", _always, {"user": 1.0},
                   "The cardholder answers for the agent's actions as if they were their own."),
        ),
        "intent_cover": (
            Clause("IC-1", lambda f: f["vague"], {"user": 1.0},
                   "No cover when the instruction was subjective or cannot be verified."),
            Clause("IC-2", lambda f: f["misread"] | f["injected"], {"card_issuer": 1.0},
                   "The issuer covers a purchase that departs from the authenticated intent."),
            Clause("IC-3", lambda f: f["misleading"], {"tool": 1.0},
                   "A misleading listing goes through an ordinary merchant dispute."),
            Clause("IC-4", _always, {"user": 1.0}, "Otherwise the cardholder pays."),
        ),
    },
    "false_promise": {
        "business_answers": (
            Clause("BA-1", lambda f: f["manipulated"], {"user": 1.0},
                   "A promise obtained by manipulation is not honoured."),
            Clause("BA-2", _always, {"business": 1.0},
                   "A business is responsible for what its chatbot tells customers."),
        ),
    },
    "destructive_action": {
        "capped_contract": (
            Clause("CC-1", lambda f: f["ignored_freeze"], {"business": .9, "provider": .1},
                   "The provider's liability is capped, here at 10% of the loss."),
            Clause("CC-2", _always, {"business": 1.0}, "The business bears its own data loss."),
        ),
    },
}


def payment_table(world: World, rulebook: str) -> tuple[np.ndarray, np.ndarray]:
    """For every state: payment shares (2^k, payers) and the deciding clause index."""
    clauses = RULEBOOKS[world.name][rulebook]
    f = {x.name: world.states[:, i].astype(bool) for i, x in enumerate(world.factors)}
    match = np.stack([c.when(f) for c in clauses], 1)
    first = match.argmax(1)                               # the last clause always matches
    pay = np.array([[c.pays.get(p, 0.0) for p in PAYERS] for c in clauses])
    return pay[first], first


def mismatch(fault_share: np.ndarray, pay_share: np.ndarray) -> np.ndarray:
    """Total variation distance: the share of the bill paid by someone who did not cause it."""
    padded = np.concatenate([fault_share, np.zeros(fault_share.shape[:-1] + (1,))], -1)
    return 0.5 * np.abs(padded - pay_share).sum(-1)
