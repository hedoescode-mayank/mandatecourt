"""Fault split when a replay is random, as with a live LLM agent.

For n parties the Shapley value is a fixed weighted sum of coalition losses:

    fault = W @ v,   v[S] = mean loss when only the parties in S act as they did

so its variance is also closed form: Var(fault_i) = sum_S W[i,S]^2 * var[S] / runs[S].
Minimising the total variance for a fixed number of runs (Neyman allocation) gives
runs[S] proportional to |w_S| * sd[S], with w_S = sqrt(sum_i W[i,S]^2). Replays are
the expensive part, so they are spent where they reduce doubt the most.
"""
from __future__ import annotations

from math import factorial

import numpy as np


def shapley_weights(n: int) -> np.ndarray:
    """(n, 2^n) matrix W with fault = W @ coalition_loss."""
    masks = np.arange(1 << n)
    has = ((masks[None] >> np.arange(n)[:, None]) & 1).astype(bool)
    size = has.sum(0)
    fact = np.array([factorial(i) for i in range(n + 1)], float)
    joined = fact[np.maximum(size - 1, 0)] * fact[n - size] / fact[n]
    absent = np.zeros_like(joined)
    ok = size < n
    absent[ok] = fact[size[ok]] * fact[n - size[ok] - 1] / fact[n]
    return np.where(has, joined, -absent)


def allocate(sd: np.ndarray, weights: np.ndarray, total: int, floor: int = 2) -> np.ndarray:
    """Integer replay counts that add up to `total` (largest remainder rounding)."""
    m = sd.size
    spare = total - floor * m
    if spare < 0:
        raise ValueError(f"need at least {floor * m} replays")
    pull = np.linalg.norm(weights, axis=0) * sd
    pull = pull / pull.sum() if pull.sum() > 0 else np.full(m, 1 / m)
    raw = spare * pull
    runs = np.floor(raw).astype(int)
    runs[np.argsort(runs - raw)[: spare - runs.sum()]] += 1
    return runs + floor


def estimate(replay, n: int, total: int, pilot: int = 8, rng=None):
    """Two-stage estimate. `replay(mask, runs, rng)` returns `runs` sampled losses.

    Returns (fault, standard_error, runs_used). The pilot sets the allocation and its
    samples are kept, so no replay is wasted. Standard deviations are shrunk towards
    the pooled value, because 8 identical pilot results do not prove zero variance.
    """
    rng = np.random.default_rng(rng)
    m = 1 << n
    if total < pilot * m:
        raise ValueError(f"need at least {pilot * m} replays")
    W = shapley_weights(n)
    first = np.stack([replay(s, pilot, rng) for s in range(m)])
    var = first.var(1, ddof=1)
    guess = np.sqrt((var * (pilot - 1) + var.mean()) / pilot)
    extra = allocate(guess, W, total - pilot * m, floor=0)
    draws = [np.concatenate([first[s], replay(s, int(extra[s]), rng)]) for s in range(m)]
    runs = pilot + extra
    mean = np.array([d.mean() for d in draws])
    spread = np.array([d.var(ddof=1) for d in draws])
    spread = (spread * (runs - 1) + spread.mean()) / runs
    return W @ mean, np.sqrt((W ** 2) @ (spread / runs)), runs
