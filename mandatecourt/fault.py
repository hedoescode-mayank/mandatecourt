"""Fault split. Exact Shapley values with no loop over orderings.

The textbook Shapley value averages over n! orderings of the parties. Any loss
table can instead be written as a sum of joint effects (Harsanyi dividends):

    loss(a) = sum over factor sets T of  m[T] * product(a_i for i in T)

A joint effect needs every factor in T, so each party involved carries an equal
part of it. That gives the shortcut this module is built on:

    fault(party) = sum over T inside a  of  m[T] / (number of parties in T)

Like n(n+1)/2 replacing a running sum, two bit transforms and one division replace
all the orderings. Cost: O(k * 2^k) once per world, then a table lookup per case.
"""
from __future__ import annotations

import numpy as np

from .worlds import PARTIES, World

N = len(PARTIES)


def _bit_transform(table: np.ndarray, sign: int) -> np.ndarray:
    """sign=-1: Mobius (table -> joint effects). sign=+1: zeta (its inverse).

    Works on axis 0, whose length must be a power of two.
    """
    out = np.array(table, dtype=float)
    size = out.shape[0]
    k = size.bit_length() - 1
    if size != 1 << k:
        raise ValueError("axis 0 must have length 2^k")
    tail = out.shape[1:]
    for i in range(k):
        cube = out.reshape((-1, 2, 1 << i) + tail)      # axis 1 is bit i
        cube[:, 1] += sign * cube[:, 0]
    return out


def joint_effects(loss: np.ndarray) -> np.ndarray:
    return _bit_transform(loss, -1)


def parties_in(world: World) -> np.ndarray:
    """(2^k, parties) table: does factor set T involve this party?"""
    owns = np.eye(N, dtype=int)[world.owner]             # (k, parties)
    return (world.states @ owns) > 0


def fault_table(world: World, loss: np.ndarray | None = None) -> np.ndarray:
    """Fault of every party in every possible state, shape (2^k, parties).

    Rows add up to the loss in that state, so no blame is lost or invented.
    """
    loss = world.loss if loss is None else np.asarray(loss, float)
    if abs(loss[0]) > 1e-12:
        raise ValueError("loss must be 0 when every party did its duty")
    involved = parties_in(world)
    count = np.maximum(involved.sum(1, keepdims=True), 1)
    return _bit_transform(joint_effects(loss)[:, None] * involved / count, +1)


def shares(fault: np.ndarray) -> np.ndarray:
    """Turn fault amounts into shares that add to 1. All zeros stays all zeros."""
    total = fault.sum(-1, keepdims=True)
    return np.divide(fault, total, out=np.zeros_like(fault, dtype=float), where=total > 1e-12)


def main_cause(fault: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """True for each party tied for the largest fault (ties are real, keep them)."""
    top = fault.max(-1, keepdims=True)
    return (fault >= top - tol) & (top > tol)
