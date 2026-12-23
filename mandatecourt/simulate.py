"""Make synthetic cases with a known answer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evidence import sensor_factor
from .worlds import World


@dataclass
class Cases:
    state: np.ndarray            # (cases,) hidden truth as a bitmask
    signal: np.ndarray           # (cases, sensors) 1, 0 or -1 for missing
    loss_share: np.ndarray       # (cases,) measured loss share


def true_prior(world: World) -> np.ndarray:
    """P(state | loss happened). A court only sees cases where something was lost."""
    p = np.array([f.rate for f in world.factors])
    joint = np.prod(np.where(world.states, p, 1 - p), 1) * (world.loss > 0)
    return joint / joint.sum()


def draw(world: World, n: int, rng=None, missing: float = 0.15, noise: float = 0.05,
         allowed: np.ndarray | None = None, drop: str | None = None) -> Cases:
    """`missing` loses whole records, as in real life, not single signals.
    `allowed` limits the states drawn. `drop` removes one record type everywhere."""
    rng = np.random.default_rng(rng)
    prior = true_prior(world)
    if allowed is not None:
        prior = prior * allowed
        prior = prior / prior.sum()
    state = rng.choice(len(prior), n, p=prior)
    breach = world.states[state][:, sensor_factor(world)]
    tpr = np.array([s.tpr for s in world.sensors])
    fpr = np.array([s.fpr for s in world.sensors])
    signal = (rng.random(breach.shape) < np.where(breach, tpr, fpr)).astype(int)
    records = sorted({s.record for s in world.sensors})
    column = np.array([records.index(s.record) for s in world.sensors])
    lost = rng.random((n, len(records))) < missing
    if drop is not None and drop in records:
        lost[:, records.index(drop)] = True
    signal[lost[:, column]] = -1
    measured = np.clip(world.loss[state] + rng.normal(0, noise, n), 0, 1.2)
    return Cases(state, signal, measured)
