from itertools import permutations

import numpy as np
import pytest

from mandatecourt.court import judge, review_threshold, safeguard_plan
from mandatecourt.evidence import learn, posterior, sensor_factor
from mandatecourt.fault import N, _bit_transform, fault_table, joint_effects, shares
from mandatecourt.replay import allocate, estimate, shapley_weights
from mandatecourt.rules import RULEBOOKS, mismatch, payment_table
from mandatecourt.simulate import draw, true_prior
from mandatecourt.worlds import WORLDS

worlds = pytest.mark.parametrize("world", WORLDS.values(), ids=WORLDS.keys())


def coalition_loss(world, state, members):
    """Replay: parties outside `members` do their duty."""
    keep = sum(1 << i for i, p in enumerate(world.owner) if p in members)
    return world.loss[state & keep]


def slow_shapley(world, state):
    out = np.zeros(N)
    orders = list(permutations(range(N)))
    for order in orders:
        inside = set()
        for p in order:
            before = coalition_loss(world, state, inside)
            inside.add(p)
            out[p] += coalition_loss(world, state, inside) - before
    return out / len(orders)


@worlds
def test_shortcut_equals_all_orderings(world):
    fast = fault_table(world)
    slow = np.array([slow_shapley(world, s) for s in range(1 << world.k)])
    np.testing.assert_allclose(fast, slow, atol=1e-12)


@worlds
def test_no_blame_lost_or_given_to_the_innocent(world):
    table = fault_table(world)
    np.testing.assert_allclose(table.sum(1), world.loss, atol=1e-12)
    did_breach = (world.states @ np.eye(N)[world.owner]) > 0
    assert np.all(np.abs(table[~did_breach]) < 1e-12)


def test_transforms_are_inverses():
    x = np.random.default_rng(0).random((64, 3))
    np.testing.assert_allclose(_bit_transform(joint_effects(x), 1), x)


def test_weight_matrix_matches_the_shortcut():
    world, state = WORLDS["wrong_purchase"], 0b1111111
    v = np.array([coalition_loss(world, state, {p for p in range(N) if m >> p & 1}) for m in range(1 << N)])
    np.testing.assert_allclose(shapley_weights(N) @ v, fault_table(world)[state], atol=1e-12)


@worlds
def test_posterior_matches_direct_bayes(world):
    c = draw(world, 40, rng=1)
    b = learn(world, c.state, c.signal)
    fast = posterior(world, b, c.signal[:1])[0]
    idx = sensor_factor(world)
    slow = b.prior.copy()
    for s in range(len(slow)):
        for j, z in enumerate(c.signal[0]):
            if z >= 0:
                p = b.tpr[j] if world.states[s, idx[j]] else b.fpr[j]
                slow[s] *= p if z else 1 - p
    np.testing.assert_allclose(fast, slow / slow.sum(), atol=1e-12)


def test_all_records_missing_returns_the_prior():
    world = WORLDS["false_promise"]
    c = draw(world, 200, rng=2)
    b = learn(world, c.state, c.signal)
    np.testing.assert_allclose(posterior(world, b, np.full((1, len(world.sensors)), -1))[0], b.prior)


@worlds
def test_confidence_is_honest(world):
    """Among cases judged with confidence c, about c of them should be right."""
    train, test = draw(world, 3000, rng=3), draw(world, 20000, rng=4)
    r = judge(world, learn(world, train.state, train.signal), test.signal, test.loss_share)
    top = fault_table(world)
    right = top[test.state, r.cause] >= top[test.state].max(1) - 1e-9
    assert abs(right.mean() - r.confidence.mean()) < 0.03


@worlds
def test_payment_always_adds_up(world):
    for book in RULEBOOKS[world.name]:
        pay, _ = payment_table(world, book)
        np.testing.assert_allclose(pay.sum(1), 1)
        gap = mismatch(shares(fault_table(world))[world.loss > 0], pay[world.loss > 0])
        assert gap.min() >= -1e-12 and gap.max() <= 1 + 1e-12


@worlds
def test_safeguard_plan_matches_trying_every_plan(world):
    prior, cost = true_prior(world), np.linspace(2, 9, world.k)
    names, total = safeguard_plan(world, prior, 100.0, cost)
    slow = [100 * sum(prior[a] * world.loss[a & ~g] for a in range(1 << world.k))
            + sum(cost[i] for i in range(world.k) if g >> i & 1) for g in range(1 << world.k)]
    np.testing.assert_allclose(total, slow)
    chosen = sum(1 << i for i, f in enumerate(world.factors) if f.name in names)
    assert slow[chosen] == pytest.approx(min(slow))


def test_allocation_spends_exactly_the_budget():
    W = shapley_weights(4)
    runs = allocate(np.random.default_rng(0).random(16), W, 500)
    assert runs.sum() == 500 and runs.min() >= 2


def test_random_replay_intervals_cover_the_truth():
    n = 3
    p = np.array([0, .1, .2, .5, .1, .6, .4, .95])
    truth = shapley_weights(n) @ p
    rng = np.random.default_rng(5)
    hits = np.zeros(n)
    trials = 400
    for _ in range(trials):
        est, se, runs = estimate(lambda s, r, g: (g.random(r) < p[s]).astype(float), n, 400, rng=rng)
        assert runs.sum() == 400
        hits += np.abs(est - truth) <= 1.96 * se
    assert np.all(hits / trials > 0.91)


def test_threshold():
    assert review_threshold(1, 5) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        review_threshold(6, 5)


@worlds
def test_no_party_is_guilty_by_design(world):
    """The first draft made the provider a main cause in every purchase case, so a
    one-line baseline scored 100%. Keep every world a real question."""
    top = fault_table(world)
    always = true_prior(world) @ (top >= top.max(1, keepdims=True) - 1e-9)
    assert always.max() < 0.8
