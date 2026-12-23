"""From messy records to a probability for every version of events.

Signals: 1 = record points to a breach, 0 = record points away, -1 = missing.
Given a state, signals are treated as independent, so the log-likelihood of every
case under every state is a matrix product. No loop over cases or states.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .worlds import World


@dataclass
class Beliefs:
    """What the court learned from labelled past cases."""
    prior: np.ndarray            # (2^k,) P(state | a loss happened)
    tpr: np.ndarray              # (sensors,)
    fpr: np.ndarray              # (sensors,)
    loss: np.ndarray             # (2^k,) the court's own model of the mechanism
    noise: float = 0.05          # spread of the measured loss share


def sensor_factor(world: World) -> np.ndarray:
    return np.array([world.index(s.factor) for s in world.sensors])


def learn(world: World, state: np.ndarray, signal: np.ndarray, loss=None, strength: float = 40.0) -> Beliefs:
    """Fit by counting. Beta(1,1) smoothing for sensors.

    The state prior blends observed counts with an independent-factors guess worth
    `strength` cases, so a state never seen in training keeps a non-zero chance.
    """
    bits = world.states[state]
    truth = bits[:, sensor_factor(world)].astype(bool)
    hit, seen = signal == 1, signal >= 0

    def rate(group):
        return ((hit & group).sum(0) + 1) / ((seen & group).sum(0) + 2)

    p = (bits.sum(0) + 1) / (len(bits) + 2)
    guess = np.exp(world.states @ np.log(p) + (1 - world.states) @ np.log1p(-p))
    model = world.loss if loss is None else np.asarray(loss, float)
    guess = guess * (model > 0)
    guess = guess / guess.sum()
    count = np.bincount(state, minlength=len(guess))
    prior = (count + strength * guess) / (len(state) + strength)
    return Beliefs(prior, rate(truth), rate(~truth), model)


def posterior(world: World, b: Beliefs, signal: np.ndarray, loss_share: np.ndarray | None = None) -> np.ndarray:
    """P(state | records), shape (cases, 2^k)."""
    signal = np.atleast_2d(signal)
    breach = world.states[:, sensor_factor(world)].T     # (sensors, 2^k)
    p1 = np.where(breach, b.tpr[:, None], b.fpr[:, None])
    log = (signal == 1) @ np.log(p1) + (signal == 0) @ np.log1p(-p1)
    with np.errstate(divide="ignore"):
        log = log + np.log(b.prior)
    if loss_share is not None:
        gap = (np.atleast_1d(loss_share)[:, None] - b.loss) / b.noise
        log = log - 0.5 * np.minimum(gap ** 2, 25.0)     # capped: a wrong loss model must not veto everything
    log = log - log.max(1, keepdims=True)
    out = np.exp(log)
    return out / out.sum(1, keepdims=True)
