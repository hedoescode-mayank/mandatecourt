"""Tests for senior-track modules and harnesses (S1-S5)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.s1_llm_reader import _make_mock_llm, evaluate_reader  # noqa: E402
from experiments.s2_human_label import cohen_kappa, evaluate_labels, prepare_bundle  # noqa: E402
from experiments.s3_who_and_when import _shapley_cascade, extract_task  # noqa: E402
from experiments.s4_prompt_injection import verify_structural_guards  # noqa: E402
from experiments.s5_graphrag import CORPUS_DIR, evaluate as eval_s5  # noqa: E402
from mandatecourt.senior.rule_graph import RuleGraph  # noqa: E402


def test_s1_mock_oracle_pipeline():
    res = evaluate_reader(_make_mock_llm("oracle", seed=0), cases_per_world=10, seed=0,
                          mode="mock_self_test", model_label="mock-oracle")
    assert res["mode"] == "mock_self_test"
    for w_stats in res["worlds"].values():
        assert w_stats["observed_signal_accuracy"] == 1.0
        assert w_stats["ruling_drop_pts"] == 0.0
        assert w_stats["cause_agreement_with_oracle"] == 1.0


def test_s2_bundle_and_kappa_round_trip(tmp_path):
    meta = prepare_bundle(tmp_path, n=12, seed=7)
    assert meta["cases"] == 12
    assert (tmp_path / "labeller.html").exists()
    # Confirm blind CSVs have empty labels and no ground-truth column.
    with (tmp_path / "annotator_a.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["label"] == "" for r in rows)
    assert "state" not in rows[0]

    # Unit-test evaluator using synthetic labels (NOT real human labels).
    key = json.loads((tmp_path / "answer_key.json").read_text(encoding="utf-8"))
    for out_name, flip in (("fake_a.csv", False), ("fake_b.csv", True)):
        with (tmp_path / out_name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for idx, r in enumerate(rows):
                val = key["answers"][r["case_id"]]["signal"][int(r["sensor_idx"])]
                if flip and idx % 10 == 0 and val >= 0:
                    val = 1 - val
                w.writerow({**r, "label": str(val)})

    assert cohen_kappa([1, 0, -1, 1], [1, 0, -1, 1]) == pytest.approx(1.0)
    rep = evaluate_labels(tmp_path / "fake_a.csv", tmp_path / "fake_b.csv", tmp_path / "answer_key.json")
    assert rep["accuracy_a_vs_truth"] == 1.0
    assert 0.8 < rep["cohen_kappa_3class"] < 1.0


def test_s3_shapley_cascade_sums_to_one_and_extracts_cleanly():
    shares = _shapley_cascade(np.array([0.8, 0.3, 0.1]), np.array([1.0, 0.5, 0.2]))
    assert shares.shape == (3,)
    assert shares.sum() == pytest.approx(1.0)
    assert np.all(shares >= 0.0)
    assert shares[0] > shares[1] > shares[2]

    hc_dir = ROOT / "data" / "who_and_when" / "raw" / "Hand-Crafted"
    if hc_dir.exists():
        sample = sorted(hc_dir.glob("*.json"))[0]
        task = extract_task(sample, "Hand-Crafted")
        assert task["features"].shape == (len(task["candidates"]), 12)
        assert set(np.unique(task["features"])).issubset({0, 1})


def test_s4_structural_guards():
    guards = verify_structural_guards()
    assert guards["cross_record_keys_dropped"] is True
    assert guards["malformed_defaults_to_missing"] is True
    assert guards["lying_draft_problems_caught"] >= 3
    assert guards["template_passes_check"] is True


def test_s5_graphrag_provenance_and_beats_flat_recall():
    graph = RuleGraph.from_directory(CORPUS_DIR)
    provs = {n.provenance for n in graph.nodes}
    assert provs == {"REAL_PUBLIC_REFERENCE_SUMMARY", "SYNTHETIC_ILLUSTRATIVE_POLICY"}
    rep = eval_s5(CORPUS_DIR, k=4)
    assert rep["metrics"]["graphrag_1hop"]["linked_context_recall_at_k"] > (
        rep["metrics"]["tfidf_flat"]["linked_context_recall_at_k"]
    )
