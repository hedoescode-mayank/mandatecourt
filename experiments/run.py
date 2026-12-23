"""All MandateCourt experiments. Prints a time estimate, then writes results/.

    python experiments/run.py            full run
    python experiments/run.py --quick    2 seeds, smaller test sets
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mandatecourt.court import judge, safeguard_plan  # noqa: E402
from mandatecourt.evidence import learn, posterior, sensor_factor  # noqa: E402
from mandatecourt.fault import N, fault_table, main_cause, shares  # noqa: E402
from mandatecourt.replay import allocate, shapley_weights  # noqa: E402
from mandatecourt.rules import RULEBOOKS, mismatch, payment_table  # noqa: E402
from mandatecourt.simulate import draw, true_prior  # noqa: E402
from mandatecourt.worlds import PARTIES, PROVIDER, WORLDS  # noqa: E402

COST_REVIEW, COST_ERROR = 1.0, 5.0


def right(world, state, cause):
    return main_cause(fault_table(world))[state, cause]


def flagged(world, signal):
    """Blame split equally over factors the records point to. No idea of cause."""
    idx, votes = sensor_factor(world), np.zeros((len(signal), world.k))
    np.add.at(votes.T, idx, np.where(signal == 1, 1, np.where(signal == 0, -1, 0)).T)
    return (votes > 0) @ np.eye(N)[world.owner]


def mean_ci(x):
    x = np.asarray(x, float)
    half = 2.262 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) == 10 else np.nan
    return [round(float(x.mean()), 4), None if np.isnan(half) else round(float(half), 4)]


def compare(world, seed, n_train, n_test, unseen=False):
    rng = np.random.default_rng(seed)
    seen = np.ones(1 << world.k)
    if unseen:                                  # hide 40% of the losing states from training
        losing = np.flatnonzero(world.loss > 0)
        seen[rng.choice(losing, int(.4 * len(losing)), replace=False)] = 0
    train = draw(world, n_train, rng, allowed=seen)
    test = draw(world, n_test, rng, allowed=1 - seen if unseen else None)
    b = learn(world, train.state, train.signal)
    r = judge(world, b, test.signal, test.loss_share, COST_REVIEW, COST_ERROR)
    label = fault_table(world)[train.state].argmax(1)
    x = lambda c: np.column_stack([np.where(c.signal < 0, np.nan, c.signal), c.loss_share])
    boost = HistGradientBoostingClassifier(max_iter=100, min_samples_leaf=5, random_state=seed).fit(x(train), label)
    likely = (posterior(world, b, test.signal, test.loss_share) @ world.states > .5) @ np.eye(N)[world.owner]
    guess = {
        "blame_the_provider": np.full(n_test, PROVIDER),
        "most_common_cause": np.full(n_test, np.bincount(label).argmax()),
        "count_red_flags": flagged(world, test.signal).argmax(1),
        "bayes_without_replay": likely.argmax(1),
        "gradient_boosting": boost.predict(x(test)),
        "mandatecourt": r.cause,
    }
    acc = {k: right(world, test.state, v).mean() for k, v in guess.items()}
    ok = right(world, test.state, r.cause)
    truth = shares(fault_table(world))[test.state]
    clear = main_cause(fault_table(world))[test.state].sum(1) == 1
    strict = {k: right(world, test.state, v)[clear].mean() for k, v in guess.items()}
    extra = {
        "share_error": .5 * np.abs(r.fault - truth).sum(1).mean(),
        "abstain_rate": r.abstain.mean(),
        "accuracy_when_deciding": ok[~r.abstain].mean(),
        "cost_no_abstain": COST_ERROR * (1 - ok.mean()),
        "cost_with_abstain": np.where(r.abstain, COST_REVIEW, COST_ERROR * (1 - ok)).mean(),
    }
    return acc, extra, strict


def wrong_model(world, seed, n_train, n_test):
    """The court believes one factor does not matter. Try each factor in turn."""
    rng = np.random.default_rng(seed)
    train, test = draw(world, n_train, rng), draw(world, n_test, rng)
    masks, out = np.arange(1 << world.k), {}
    for i, f in enumerate(world.factors):
        # "does not matter" = the loss is the same as if this breach were always present;
        # but a world with no breaches at all must still lose nothing
        loss = world.loss[masks | 1 << i].copy()
        loss[masks & ~(1 << i) == 0] = 0
        b = learn(world, train.state, train.signal, loss=loss)
        r = judge(world, b, test.signal, test.loss_share)
        out[f.name] = right(world, test.state, r.cause).mean()
    return out


def records(world, seed, n_train, n_test):
    """How much accuracy goes when one record type is never kept?"""
    out = {}
    for rec in [None] + sorted({s.record for s in world.sensors}):
        train = draw(world, n_train, np.random.default_rng(seed), drop=rec)
        test = draw(world, n_test, np.random.default_rng(seed + 1000), drop=rec)
        r = judge(world, learn(world, train.state, train.signal), test.signal, test.loss_share)
        out[rec or "all_kept"] = right(world, test.state, r.cause).mean()
    return out


def replay_budget(seed, budgets=(256, 512, 1024, 2048)):
    """RMSE of the fault split: equal, two-stage and ideal allocation, 1,500 trials each."""
    from mandatecourt.replay import estimate
    rng, W = np.random.default_rng(seed), shapley_weights(4)
    # success rates of a noisy agent: most coalitions are near 0 or 1, a few are uncertain
    p = np.clip(np.array([bin(m).count("1") / 4 for m in range(16)]) ** 3 + rng.normal(0, .08, 16), .01, .99)
    p[0] = 0.0
    truth, sd, out = W @ p, np.sqrt(p * (1 - p)), {}
    for total in budgets:
        row = {}
        for name, runs in (("equal", np.full(16, total // 16)), ("ideal", allocate(sd, W, total))):
            v = rng.binomial(runs, p, (1500, 16)) / runs
            row[name] = np.sqrt(((v @ W.T - truth) ** 2).sum(1).mean())
        two = [estimate(lambda s, r, g: (g.random(r) < p[s]).astype(float), 4, total, rng=rng)[0] for _ in range(1500)]
        row["two_stage"] = np.sqrt(((np.array(two) - truth) ** 2).sum(1).mean())
        out[total] = {k: round(float(v), 5) for k, v in row.items()}
    return out


def average(rows):
    return {k: mean_ci([r[k] for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds, n_train, n_test = (range(2), 300, 1000) if a.quick else (range(10), 300, 4000)
    print(f"Expected time: about {'15 seconds' if a.quick else '1 minute'} on 4 CPU cores.", flush=True)
    start, res = time.time(), {"setup": {"seeds": len(seeds), "train": n_train, "test": n_test}}
    for name, w in WORLDS.items():
        runs = [compare(w, s, n_train, n_test) for s in seeds]
        hidden = [compare(w, s, n_train, n_test, unseen=True) for s in seeds]
        prior, t = true_prior(w), shares(fault_table(w))
        cause = main_cause(fault_table(w))
        pay = {}
        for book in RULEBOOKS[name]:
            p, _ = payment_table(w, book)
            differs = ~((p[:, :N] > 0) & cause).any(1)
            pay[book] = {"payer_is_not_a_main_cause": round(float(prior @ differs), 4),
                         "share_of_bill_misplaced": round(float(prior @ mismatch(t, p)), 4)}
        plan, total = safeguard_plan(w, prior, 100.0, np.full(w.k, 5.0))
        res[name] = {
            "accuracy": average([r[0] for r in runs]), "court": average([r[1] for r in runs]),
            "accuracy_one_clear_cause": average([r[2] for r in runs]),
            "accuracy_unseen": average([r[0] for r in hidden]),
            "wrong_model": average([wrong_model(w, s, n_train, n_test) for s in seeds]),
            "records": average([records(w, s, n_train, n_test) for s in seeds]),
            "payment": pay,
            "average_fault": dict(zip(PARTIES, np.round(prior @ t, 4).tolist())),
            "safeguards": {"plan": plan, "cost_before": round(float(total[0]), 2), "cost_after": round(float(total.min()), 2)},
        }
        print(f"{name}: done at {time.time() - start:.0f}s", flush=True)
    res["replay_budget_rmse"] = replay_budget(0)
    res["seconds"] = round(time.time() - start, 1)
    out = ROOT / "results" / ("quick.json" if a.quick else "results.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
