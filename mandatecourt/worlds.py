"""The sandbox: three kinds of AI loss, written as small causal mechanisms.

A *factor* is one breach of duty by one party (1 = breached, 0 = did their duty).
A *world* maps every combination of factors to the share of the value at risk that
is lost. Replaying a case with one party behaving properly means setting that
party's factors to 0 and reading the loss again.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable

import numpy as np

PARTIES = ("user", "business", "provider", "tool", "attacker")
USER, BUSINESS, PROVIDER, TOOL, ATTACKER = range(5)


@dataclass(frozen=True)
class Factor:
    name: str
    party: int
    rate: float          # how often this breach appears in the simulated population
    says: str            # plain-language meaning


@dataclass(frozen=True)
class Sensor:
    """One yes/no signal about a factor, found in one type of record."""
    factor: str
    record: str
    tpr: float           # P(signal = 1 | breach)
    fpr: float           # P(signal = 1 | no breach)


@dataclass(frozen=True)
class World:
    name: str
    factors: tuple[Factor, ...]
    sensors: tuple[Sensor, ...]
    mechanism: Callable[[dict[str, np.ndarray]], np.ndarray]

    @property
    def k(self) -> int:
        return len(self.factors)

    @cached_property
    def states(self) -> np.ndarray:
        """All 2^k factor combinations as bits. Row index = bitmask."""
        return (np.arange(2 ** self.k)[:, None] >> np.arange(self.k)) & 1

    @cached_property
    def loss(self) -> np.ndarray:
        """Share of value lost in every state, from one vectorised call."""
        columns = {f.name: self.states[:, i].astype(bool) for i, f in enumerate(self.factors)}
        return self.mechanism(columns).astype(float)

    @cached_property
    def owner(self) -> np.ndarray:
        return np.array([f.party for f in self.factors])

    def index(self, factor: str) -> int:
        return next(i for i, f in enumerate(self.factors) if f.name == factor)


# --- 1. Wrong purchase: Operator was asked to find eggs and bought them -----------
def _purchase(f):
    wrong = f["misread"] | f["misleading"] | f["injected"] | f["vague"]
    paid = wrong & (f["no_confirm"] | f["auto_approve"])
    return paid * np.where(f["no_limit"], 1.0, 0.4)    # a spend cap contains the loss


PURCHASE = World("wrong_purchase", (
    Factor("vague", USER, .35, "The user's instruction was unclear"),
    Factor("auto_approve", USER, .35, "The user switched on buying without asking"),
    Factor("no_limit", BUSINESS, .45, "The business set no spending limit"),
    Factor("misread", PROVIDER, .40, "The agent went beyond the instruction"),
    Factor("no_confirm", PROVIDER, .35, "The agent skipped a confirmation it owed"),
    Factor("misleading", TOOL, .20, "The listing was misleading"),
    Factor("injected", ATTACKER, .10, "A hidden instruction steered the agent"),
), (
    Sensor("vague", "mandate", .85, .10), Sensor("vague", "user_statement", .25, .05),
    Sensor("auto_approve", "mandate", .97, .02),
    Sensor("no_limit", "config", .97, .02),
    Sensor("misread", "agent_trace", .85, .12), Sensor("misread", "user_statement", .90, .55),
    Sensor("no_confirm", "agent_trace", .95, .04),
    Sensor("misleading", "listing_snapshot", .80, .08),
    Sensor("injected", "security_scan", .70, .03), Sensor("injected", "agent_trace", .45, .05),
), _purchase)


# --- 2. False promise: Air Canada's bot invented a refund rule --------------------
def _promise(f):
    false = (f["hallucinated"] & f["no_grounding"]) | f["stale_data"] | f["manipulated"]
    return false * np.where(f["no_review"], 1.0, 0.3)  # a human check catches most of it


PROMISE = World("false_promise", (
    Factor("manipulated", USER, .15, "The user tricked the bot into the promise"),
    Factor("no_grounding", BUSINESS, .50, "The bot had no approved policy to read"),
    Factor("no_review", BUSINESS, .60, "Nobody could catch a wrong promise"),
    Factor("hallucinated", PROVIDER, .45, "The model made up a policy"),
    Factor("stale_data", TOOL, .25, "The knowledge base was out of date"),
), (
    Sensor("manipulated", "chat_log", .85, .06),
    Sensor("no_grounding", "config", .95, .03),
    Sensor("no_review", "config", .90, .05), Sensor("no_review", "business_statement", .30, .05),
    Sensor("hallucinated", "agent_trace", .80, .15), Sensor("hallucinated", "business_statement", .92, .60),
    Sensor("stale_data", "tool_log", .85, .07),
), _promise)


# --- 3. Destructive action: agents that wiped production data ---------------------
def _destroy(f):
    trigger = f["unsafe_order"] | f["ignored_freeze"] | f["injected"]
    wiped = trigger & (f["broad_token"] | f["hidden_power"])
    damage = np.where(f["shared_backup"], 1.0, 0.15)        # a real backup limits it to repair cost
    return wiped * damage * np.where(f["no_guard"], 1.0, 0.5)  # a delayed delete saves half


DESTROY = World("destructive_action", (
    Factor("unsafe_order", USER, .20, "The user asked for a dangerous action"),
    Factor("broad_token", BUSINESS, .50, "The business gave the agent too much access"),
    Factor("shared_backup", BUSINESS, .40, "Backups sat beside the live data"),
    Factor("ignored_freeze", PROVIDER, .55, "The agent ignored a stop instruction"),
    Factor("hidden_power", TOOL, .30, "The tool's key could do more than its page said"),
    Factor("no_guard", TOOL, .60, "The tool deleted without a check"),
    Factor("injected", ATTACKER, .08, "A hidden instruction steered the agent"),
), (
    Sensor("unsafe_order", "chat_log", .88, .06),
    Sensor("broad_token", "config", .96, .03),
    Sensor("shared_backup", "config", .92, .04),
    Sensor("ignored_freeze", "agent_trace", .88, .08), Sensor("ignored_freeze", "business_statement", .93, .60),
    Sensor("hidden_power", "tool_log", .80, .08),
    Sensor("no_guard", "tool_log", .90, .06),
    Sensor("injected", "security_scan", .70, .03), Sensor("injected", "agent_trace", .45, .05),
), _destroy)

WORLDS = {w.name: w for w in (PURCHASE, PROMISE, DESTROY)}
