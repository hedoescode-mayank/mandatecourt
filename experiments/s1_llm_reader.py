"""S1: Evaluate an OpenAI-compatible LLM reader on J3 synthetic record texts.

Measures signal extraction quality (accuracy, malformed rate, per-factor confusion matrix)
and downstream MandateCourt ruling accuracy vs oracle simulator signals. Reads the API key
from an environment variable name only; never prints, logs, or writes secret values.

Live run example:
    python experiments/s1_llm_reader.py --base-url https://api.example.com/v1 \\
        --model your-model --api-key-env LLM_API_KEY --cases-per-world 50 \\
        --out results/s1_model_name.json

Pipeline self-test (NOT a real LLM result):
    python experiments/s1_llm_reader.py --dry-run-mock oracle --cases-per-world 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mandatecourt.agent import read_record  # noqa: E402
from mandatecourt.court import judge  # noqa: E402
from mandatecourt.evidence import learn  # noqa: E402
from mandatecourt.fault import fault_table, main_cause  # noqa: E402
from mandatecourt.junior.case_text import _SENTENCES, write_records  # noqa: E402
from mandatecourt.junior.llm_client import make_llm  # noqa: E402
from mandatecourt.simulate import draw  # noqa: E402
from mandatecourt.worlds import WORLDS, World  # noqa: E402


def _make_mock_llm(mode: str, seed: int = 0):
    """Deterministic parser self-test mock. Strictly NOT a real LLM evaluation."""
    rng = np.random.default_rng(seed)

    def mock(prompt: str) -> str:
        rec = prompt.split("Record type: ")[1].split("\n")[0].strip()
        text = prompt.split("<record>\n")[1].split("\n</record>")[0]
        asked_json = prompt.split("Statements: ")[1].split("\n")[0]
        asked = json.loads(asked_json)
        out = {}
        for factor in asked:
            val = -1
            for (w_name, f_name), by_val in _SENTENCES.items():
                if f_name != factor:
                    continue
                if any(s in text for s in by_val[1]):
                    val = 1
                elif any(s in text for s in by_val[0]):
                    val = 0
            if mode == "noisy" and val >= 0 and rng.random() < 0.15:
                val = 1 - val
            if mode == "noisy" and rng.random() < 0.05:
                return "not valid json"
            out[factor] = val
        return json.dumps(out)

    return mock


def evaluate_reader(llm, cases_per_world: int = 50, seed: int = 0, mode: str = "live",
                    model_label: str = "unknown") -> dict:
    """Run `llm` through `agent.read_record` on J3 texts across all worlds."""
    rng = np.random.default_rng(seed)
    report: dict = {
        "mode": mode,
        "model": model_label,
        "cases_per_world": cases_per_world,
        "seed": seed,
        "note": "SYNTHETIC J3 TEXTS. mode='mock_self_test' is pipeline verification only, NOT an LLM result.",
        "worlds": {},
    }

    for w_name, world in WORLDS.items():
        train = draw(world, 300, rng=seed)
        beliefs = learn(world, train.state, train.signal)
        test = draw(world, cases_per_world, rng=rng)
        mc_table = main_cause(fault_table(world))

        extracted = np.full_like(test.signal, -1)
        record_calls = 0
        latencies: list[float] = []
        malformed_sensors = 0
        confusion: dict[str, dict[str, int]] = {
            f"{s.record}:{s.factor}": {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "missed_to_neg1": 0, "false_fill": 0}
            for s in world.sensors
        }

        for i in range(cases_per_world):
            records = write_records(world, test.signal[i], rng)
            by_rec: dict[str, dict[str, int]] = {}
            for rec_name, text in records.items():
                t0 = time.perf_counter()
                by_rec[rec_name] = read_record(llm, world, rec_name, text)
                latencies.append(time.perf_counter() - t0)
                record_calls += 1

            for j, sensor in enumerate(world.sensors):
                true_v = int(test.signal[i, j])
                pred_v = by_rec.get(sensor.record, {}).get(sensor.factor, -1)
                extracted[i, j] = pred_v
                slot = confusion[f"{sensor.record}:{sensor.factor}"]
                if true_v == 1 and pred_v == 1:
                    slot["tp"] += 1
                elif true_v == 0 and pred_v == 0:
                    slot["tn"] += 1
                elif true_v == 0 and pred_v == 1:
                    slot["fp"] += 1
                elif true_v == 1 and pred_v == 0:
                    slot["fn"] += 1
                elif true_v >= 0 and pred_v == -1:
                    slot["missed_to_neg1"] += 1
                    malformed_sensors += 1
                elif true_v == -1 and pred_v >= 0:
                    slot["false_fill"] += 1

        observed_mask = test.signal >= 0
        exact_obs = float((extracted[observed_mask] == test.signal[observed_mask]).mean()) if observed_mask.any() else 0.0
        r_oracle = judge(world, beliefs, test.signal, test.loss_share)
        r_llm = judge(world, beliefs, extracted, test.loss_share)
        acc_oracle = float(mc_table[test.state, r_oracle.cause].mean())
        acc_llm = float(mc_table[test.state, r_llm.cause].mean())
        cause_match = float((r_oracle.cause == r_llm.cause).mean())

        report["worlds"][w_name] = {
            "record_calls": record_calls,
            "mean_latency_s": round(float(np.mean(latencies)), 4) if latencies else 0.0,
            "observed_signal_accuracy": round(exact_obs, 4),
            "observed_missed_to_neg1_rate": round(malformed_sensors / max(int(observed_mask.sum()), 1), 4),
            "ruling_accuracy_oracle_signals": round(acc_oracle, 4),
            "ruling_accuracy_extracted_signals": round(acc_llm, 4),
            "ruling_drop_pts": round((acc_oracle - acc_llm) * 100.0, 2),
            "cause_agreement_with_oracle": round(cause_match, 4),
            "abstain_rate_oracle": round(float(r_oracle.abstain.mean()), 4),
            "abstain_rate_extracted": round(float(r_llm.abstain.mean()), 4),
            "sensors": confusion,
        }

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--cases-per-world", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--dry-run-mock", choices=["oracle", "noisy"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.dry_run_mock:
        llm = _make_mock_llm(args.dry_run_mock, args.seed)
        res = evaluate_reader(llm, args.cases_per_world, args.seed, mode="mock_self_test",
                              model_label=f"mock-{args.dry_run_mock}")
    else:
        if not args.base_url or not args.model:
            ap.error("--base-url and --model are required unless --dry-run-mock is used.")
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            ap.error(f"Environment variable {args.api_key_env!r} is not set.")
        llm = make_llm(args.base_url, args.model, api_key, timeout=args.timeout)
        res = evaluate_reader(llm, args.cases_per_world, args.seed, mode="live", model_label=args.model)

    text = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
