"""S3: Real-data benchmark on the public Who&When multi-agent failure attribution dataset.

Dataset source: Kevin355/Who_and_When (Hugging Face), Zhang et al. (2025), arXiv:2505.00212.
Strictly zero label leakage: feature extraction reads ONLY `history` turns (never `mistake_agent`,
`mistake_step`, `mistake_reason`, or ground truth answers). All learned methods are evaluated
with Leave-One-Out cross-validation (LOOCV).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mandatecourt.court import review_threshold  # noqa: E402
from mandatecourt.fault import _bit_transform, joint_effects  # noqa: E402

DATA_DIR = ROOT / "data" / "who_and_when" / "raw"

ERROR_RE = re.compile(
    r"(traceback|exception|syntaxerror|typeerror|valueerror|keyerror|indexerror|nameerror|"
    r"filenotfounderror|modulenotfounderror|attributeerror|zerodivisionerror|exitcode:\s*[1-9]|"
    r"error:|failed to|timeout|http\s*(?:403|404|429|5\d\d)|segmentation fault|permission denied)",
    re.I,
)
REFUSAL_RE = re.compile(
    r"\b(cannot|unable to|could not|can't|sorry|not found|no results|captcha|"
    r"access denied|blocked|verify you are human|unfortunately|does not exist|no data)\b",
    re.I,
)
FINAL_RE = re.compile(
    r"(final answer|terminate|in conclusion|the answer is|therefore,? the final)",
    re.I,
)
VERIFY_RE = re.compile(
    r"(verif|assert|check|validat|confirm|double[- ]check|test passed|exitcode:\s*0)",
    re.I,
)
STALL_RE = re.compile(
    r"(no progress|stall|replan|try again|still cannot|let'?s reconsider|not working|wrong)",
    re.I,
)
CODE_RE = re.compile(r"```(?:python|py|bash|sh)?", re.I)

SENSOR_NAMES = (
    "exec_error",
    "repeat_loop",
    "refusal_or_stuck",
    "early_final",
    "stall_or_replan",
    "unverified_code",
    "high_turn_share",
    "first_error_agent",
    "last_active_agent",
    "is_verifier_role",
    "is_surfer_role",
    "is_orchestrator_role",
)


def norm_speaker(raw: str) -> str:
    return re.sub(r"\s*\(.*?\)\s*$", "", str(raw)).strip().lower()


def is_ignored_speaker(name: str) -> bool:
    return name in ("", "human", "user", "computer_terminal", "computerterminal")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())[:240]


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_task(path: Path, split: str) -> dict:
    """Extract strictly observable per-agent binary sensors from raw `history`."""
    d = json.loads(path.read_text(encoding="utf-8"))
    hist = d.get("history", [])
    true_agent = norm_speaker(d.get("mistake_agent", ""))

    # Ordered list of non-ignored candidate agents appearing in the trace.
    candidates: list[str] = []
    turns_by_agent: dict[str, list[tuple[int, str]]] = {}
    first_turn: dict[str, int] = {}
    last_turn: dict[str, int] = {}

    for t_idx, turn in enumerate(hist):
        spk = norm_speaker(turn.get("name", turn.get("role", "")))
        if is_ignored_speaker(spk):
            continue
        if spk not in turns_by_agent:
            candidates.append(spk)
            turns_by_agent[spk] = []
            first_turn[spk] = t_idx
        content = str(turn.get("content", ""))
        turns_by_agent[spk].append((t_idx, content))
        last_turn[spk] = t_idx

    total_agent_turns = sum(len(v) for v in turns_by_agent.values()) or 1
    first_err_agent: str | None = None
    error_step_by_agent: dict[str, int] = {}
    last_agent = max(candidates, key=lambda c: last_turn[c]) if candidates else ""

    rows: list[list[int]] = []
    early_pos: list[float] = []
    for agent in candidates:
        my_turns = turns_by_agent[agent]
        exec_err = 0
        refusal = 0
        stall = 0
        repeat_loop = 0
        early_final = 0
        unverified_code = 0
        prev_texts: list[str] = []

        for t_idx, text in my_turns:
            # Look at agent output plus an immediately following terminal/tool turn (if any).
            next_term = ""
            if t_idx + 1 < len(hist):
                nxt = hist[t_idx + 1]
                nsp = norm_speaker(nxt.get("name", nxt.get("role", "")))
                if nsp in ("computer_terminal", "computerterminal"):
                    next_term = str(nxt.get("content", ""))
            if ERROR_RE.search(text) or ERROR_RE.search(next_term):
                exec_err = 1
                error_step_by_agent.setdefault(agent, t_idx)
            if REFUSAL_RE.search(text) or REFUSAL_RE.search(next_term):
                refusal = 1
                error_step_by_agent.setdefault(agent, t_idx)
            if STALL_RE.search(text):
                stall = 1
            if CODE_RE.search(text) and not VERIFY_RE.search(next_term):
                unverified_code = 1
            if FINAL_RE.search(text) and t_idx < len(hist) - 2:
                early_final = 1
            nt = _norm_text(text)
            if nt and any(_jaccard(nt, p) >= 0.8 for p in prev_texts):
                repeat_loop = 1
            if nt:
                prev_texts.append(nt)

        high_share = int(len(my_turns) / total_agent_turns > 0.5)
        is_verifier = int(any(k in agent for k in ("verif", "valid", "check", "debug", "audit")))
        is_surfer = int("surfer" in agent or "web" in agent or "browser" in agent)
        is_orch = int("orchestr" in agent or "manager" in agent or "plan" in agent)
        last_flag = int(agent == last_agent)
        early_pos.append(1.0 - first_turn[agent] / max(len(hist), 1))

        rows.append([
            exec_err, repeat_loop, refusal, early_final, stall,
            unverified_code, high_share, 0, last_flag,
            is_verifier, is_surfer, is_orch,
        ])

    if error_step_by_agent:
        first_err_agent = min(error_step_by_agent, key=error_step_by_agent.get)
        rows[candidates.index(first_err_agent)][7] = 1

    n_turns = [len(turns_by_agent[a]) for a in candidates]
    return {
        "id": path.name,
        "split": split,
        "candidates": candidates,
        "features": np.array(rows, dtype=int),
        "n_turns": n_turns,
        "first_pos": early_pos,
        "true_idx": candidates.index(true_agent),
        "true_agent": true_agent,
        "mistake_reason": str(d.get("mistake_reason", ""))[:220],
        "mistake_step": int(str(d.get("mistake_step", "0")).strip()),
        "history_len": len(hist),
    }


def _shapley_cascade(breach_prob: np.ndarray, upstream_order: np.ndarray) -> np.ndarray:
    """Exact Shapley fault split over a cascading failure mechanism on up to m agents.

    Mechanism: loss(coalition S) = 1 if any active member breached, weighted slightly higher when
    the earliest active breaching member sits upstream (models downstream error propagation):
        loss(S) = 1 - prod_{i in S} (1 - u_i),  where u_i = 0.7 + 0.3 * upstream_order[i]
    Wait: for exact Shapley over binary breach states, weight by P(breach_vec | sensors) directly!
    Using bit transforms (same O(m * 2^m) engine as mandatecourt/fault.py).
    """
    m = len(breach_prob)
    if m == 1:
        return np.array([1.0])
    # Guard against huge team sizes (Who&When has max m=4).
    if m > 10:
        return breach_prob / max(breach_prob.sum(), 1e-12)
    states = (np.arange(1 << m)[:, None] >> np.arange(m)) & 1
    p = np.clip(breach_prob, 1e-4, 1 - 1e-4)
    joint = np.prod(np.where(states, p, 1 - p), axis=1)
    # Condition on failure having occurred (true_prior rule from simulate.py).
    u = 0.7 + 0.3 * upstream_order
    # Coalition loss: failure triggered by any breaching member with severity max(u_i) among active breaches.
    loss = (states * u[None, :]).max(axis=1)
    loss[0] = 0.0
    joint = joint * (loss > 0)
    if joint.sum() <= 0:
        return np.full(m, 1.0 / m)
    post = joint / joint.sum()
    # Exact Shapley via Mobius -> divide by coalition cardinality -> zeta (mandatecourt.fault.py).
    m_eff = joint_effects(loss)
    card = np.maximum(states.sum(axis=1, keepdims=True), 1)
    ft = _bit_transform(m_eff[:, None] * states / card, +1)
    # Normalize each state row into fault share (matches fault.shares).
    tot = ft.sum(axis=1, keepdims=True)
    sh = np.divide(ft, tot, out=np.zeros_like(ft), where=tot > 1e-12)
    return post @ sh


def _fit_nb(X_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Beta(1,1)-smoothed Bernoulli likelihoods (mirrors mandatecourt.evidence.learn)."""
    pos = y_tr == 1
    neg = ~pos
    prior = (pos.sum() + 1.0) / (len(y_tr) + 2.0)
    tpr = (X_tr[pos].sum(axis=0) + 1.0) / (pos.sum() + 2.0)
    fpr = (X_tr[neg].sum(axis=0) + 1.0) / (neg.sum() + 2.0)
    return float(prior), tpr, fpr


def _nb_probs(X: np.ndarray, prior: float, tpr: np.ndarray, fpr: np.ndarray) -> np.ndarray:
    lp1 = np.log(prior) + X @ np.log(tpr) + (1 - X) @ np.log1p(-tpr)
    lp0 = np.log1p(-prior) + X @ np.log(fpr) + (1 - X) @ np.log1p(-fpr)
    mx = np.maximum(lp1, lp0)
    p1 = np.exp(lp1 - mx)
    p0 = np.exp(lp0 - mx)
    return p1 / (p1 + p0)


def evaluate_split(split: str) -> dict:
    files = sorted((DATA_DIR / split).glob("*.json"))
    tasks = [extract_task(f, split) for f in files]
    n = len(tasks)
    nontrivial = np.array([len(t["candidates"]) >= 2 for t in tasks])

    methods = [
        "random_uniform",
        "first_agent",
        "last_agent",
        "most_turns",
        "most_common_role",
        "count_red_flags",
        "bayes_independent",
        "mandatecourt_shapley",
        "logistic_regression",
        "gradient_boosting",
    ]
    correct = {m: np.zeros(n, dtype=float) for m in methods}
    mc_conf = np.zeros(n, dtype=float)
    mc_pred_names: list[str] = []
    mistakes: list[dict] = []

    # Sensor diagnostic counts
    pos_hits = np.zeros(len(SENSOR_NAMES), dtype=int)
    neg_hits = np.zeros(len(SENSOR_NAMES), dtype=int)
    n_pos_rows, n_neg_rows = 0, 0
    for t in tasks:
        for i in range(len(t["candidates"])):
            if i == t["true_idx"]:
                pos_hits += t["features"][i]
                n_pos_rows += 1
            else:
                neg_hits += t["features"][i]
                n_neg_rows += 1

    # Leave-One-Out CV over tasks (zero leakage across tasks).
    for hold in range(n):
        tr_tasks = [tasks[k] for k in range(n) if k != hold]
        te = tasks[hold]
        X_tr = np.vstack([t["features"] for t in tr_tasks])
        y_tr = np.concatenate([
            np.array([1 if i == t["true_idx"] else 0 for i in range(len(t["candidates"]))], dtype=int)
            for t in tr_tasks
        ])
        X_te = te["features"]
        y_true = te["true_idx"]
        cands = te["candidates"]

        # Heuristics
        correct["random_uniform"][hold] = 1.0 / len(cands)
        correct["first_agent"][hold] = float(0 == y_true)
        correct["last_agent"][hold] = float(int(np.argmax(X_te[:, 8])) == y_true)
        correct["most_turns"][hold] = float(int(np.argmax(te["n_turns"])) == y_true)
        role_counts = Counter(t["true_agent"] for t in tr_tasks)
        best_role_idx = int(np.argmax([role_counts.get(c, 0) for c in cands]))
        correct["most_common_role"][hold] = float(best_role_idx == y_true)
        correct["count_red_flags"][hold] = float(int(np.argmax(X_te[:, :9].sum(axis=1))) == y_true)

        # Bayes independent (MandateCourt evidence module style)
        prior, tpr, fpr = _fit_nb(X_tr, y_tr)
        nb_p = _nb_probs(X_te, prior, tpr, fpr)
        correct["bayes_independent"][hold] = float(int(np.argmax(nb_p)) == y_true)

        # MandateCourt exact Shapley cascading fault attribution
        upstream = np.array(te["first_pos"], dtype=float)
        fault_share = _shapley_cascade(nb_p, upstream)
        mc_idx = int(np.argmax(fault_share))
        mc_conf[hold] = float(fault_share[mc_idx])
        mc_pred_names.append(cands[mc_idx])
        correct["mandatecourt_shapley"][hold] = float(mc_idx == y_true)
        if mc_idx != y_true and len(mistakes) < 5:
            mistakes.append({
                "file": te["id"],
                "candidates": cands,
                "predicted": cands[mc_idx],
                "predicted_share": round(float(fault_share[mc_idx]), 3),
                "true_agent": te["true_agent"],
                "mistake_step": te["mistake_step"],
                "mistake_reason": te["mistake_reason"],
            })

        # Sklearn baselines
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X_tr, y_tr)
        lr_p = lr.predict_proba(X_te)[:, 1]
        correct["logistic_regression"][hold] = float(int(np.argmax(lr_p)) == y_true)

        gb = HistGradientBoostingClassifier(max_iter=60, min_samples_leaf=5, random_state=0).fit(X_tr, y_tr)
        gb_p = gb.predict_proba(X_te)[:, 1]
        correct["gradient_boosting"][hold] = float(int(np.argmax(gb_p)) == y_true)

    # Abstain evaluation (Chow's rule: cost_review=1, cost_error=5 -> threshold 0.8)
    thr = review_threshold(1.0, 5.0)
    mc_ok = correct["mandatecourt_shapley"]
    abstain = mc_conf < thr
    cost_no_abs = float(5.0 * (1.0 - mc_ok.mean()))
    cost_with_abs = float(np.where(abstain, 1.0, 5.0 * (1.0 - mc_ok)).mean())

    sensors_diag = {
        name: {
            "rate_when_cause": round(float(pos_hits[j] / max(n_pos_rows, 1)), 3),
            "rate_when_not_cause": round(float(neg_hits[j] / max(n_neg_rows, 1)), 3),
        }
        for j, name in enumerate(SENSOR_NAMES)
    }

    return {
        "split": split,
        "tasks_total": n,
        "tasks_nontrivial_ge2_agents": int(nontrivial.sum()),
        "accuracy_all": {m: round(float(correct[m].mean()), 4) for m in methods},
        "accuracy_nontrivial": {m: round(float(correct[m][nontrivial].mean()), 4) for m in methods},
        "mandatecourt_calibration": {
            "mean_confidence": round(float(mc_conf.mean()), 4),
            "actual_accuracy": round(float(mc_ok.mean()), 4),
            "gap_conf_minus_acc": round(float(mc_conf.mean() - mc_ok.mean()), 4),
        },
        "mandatecourt_abstain_cost_1_5": {
            "threshold": thr,
            "abstain_rate": round(float(abstain.mean()), 4),
            "accuracy_when_deciding": None if (~abstain).sum() == 0 else round(float(mc_ok[~abstain].mean()), 4),
            "cost_no_abstain": round(cost_no_abs, 4),
            "cost_with_abstain": round(cost_with_abs, 4),
        },
        "sensor_rates": sensors_diag,
        "sample_failures": mistakes[:3],
    }


def main() -> None:
    res = {
        "dataset": "Kevin355/Who_and_When (real public multi-agent failure logs, arXiv:2505.00212)",
        "protocol": "Leave-One-Out CV over tasks; observable history-only features (no label leakage).",
        "splits": {
            "Hand-Crafted": evaluate_split("Hand-Crafted"),
            "Algorithm-Generated": evaluate_split("Algorithm-Generated"),
        },
    }
    out = ROOT / "results" / "s3_who_and_when.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
