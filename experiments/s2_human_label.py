"""S2: Blind human-labelling bundle generator and inter-annotator agreement analyzer.

Never fabricates human labels. Generates a blind 100-case J3 text bundle for two real people
(CSV + offline single-file HTML labeller), keeps the answer key sealed separately, and evaluates
inter-annotator agreement (Cohen's kappa, exact match) and MandateCourt accuracy on human labels.

Usage:
    python experiments/s2_human_label.py prepare --n 100 --seed 42
    python experiments/s2_human_label.py evaluate --a labels_a.csv --b labels_b.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mandatecourt.agent import questions  # noqa: E402
from mandatecourt.court import judge  # noqa: E402
from mandatecourt.evidence import learn  # noqa: E402
from mandatecourt.fault import fault_table, main_cause  # noqa: E402
from mandatecourt.junior.case_text import write_records  # noqa: E402
from mandatecourt.simulate import draw  # noqa: E402
from mandatecourt.worlds import WORLDS  # noqa: E402

DEFAULT_DIR = ROOT / "data" / "s2_human_labels"
LABEL_FIELDS = ["case_id", "world", "record", "sensor_idx", "factor", "statement", "record_text", "label"]


def cohen_kappa(a: list[int], b: list[int], classes: tuple[int, ...] = (-1, 0, 1)) -> float | None:
    """Compute unweighted Cohen's kappa. Returns None if chance agreement is 1.0 or empty."""
    if len(a) != len(b) or not a:
        return None
    n = float(len(a))
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in classes)
    if abs(1.0 - p_e) < 1e-12:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def _render_html(items: list[dict]) -> str:
    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MandateCourt S2 Blind Labeller</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 16px; color: #111827; background: #f9fafb; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px; margin-bottom: 16px; }}
  .meta {{ color: #6b7280; font-size: 13px; margin-bottom: 8px; }}
  .record {{ background: #f3f4f6; padding: 14px; border-radius: 8px; line-height: 1.5; margin: 12px 0; }}
  .stmt {{ font-weight: 600; margin: 12px 0 8px; }}
  button {{ padding: 8px 14px; margin-right: 8px; border: 1px solid #d1d5db; border-radius: 6px; background: #fff; cursor: pointer; font-size: 14px; }}
  button.active {{ background: #0f766e; color: #fff; border-color: #0f766e; }}
  button.primary {{ background: #1d4ed8; color: #fff; border-color: #1d4ed8; }}
  .row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  progress {{ width: 220px; height: 14px; }}
</style>
</head>
<body>
  <h1>MandateCourt S2 Blind Labeller</h1>
  <p>Read the record excerpt as evidence only. For each statement, answer <strong>1</strong> (supports), <strong>0</strong> (contradicts), or <strong>-1</strong> (not stated). Do not discuss labels with the other annotator.</p>
  <div class="card row">
    <label>Annotator ID: <select id="who"><option value="a">A</option><option value="b">B</option></select></label>
    <progress id="prog" value="0" max="1"></progress>
    <span id="status">0 / 0 labelled</span>
    <button class="primary" onclick="exportCsv()">Export CSV</button>
    <button onclick="clearSaved()">Reset</button>
  </div>
  <div id="box" class="card"></div>
  <div class="row">
    <button onclick="move(-1)">Prev</button>
    <button onclick="move(1)">Next</button>
  </div>
<script>
const ITEMS = {data_json};
let idx = 0;
function key() {{ return "mandatecourt_s2_" + document.getElementById("who").value; }}
function loadState() {{ try {{ return JSON.parse(localStorage.getItem(key()) || "{{}}"); }} catch {{ return {{}}; }} }}
function saveState(st) {{ localStorage.setItem(key(), JSON.stringify(st)); }}
function itemId(it) {{ return it.case_id + ":" + it.sensor_idx; }}
function setLabel(val) {{
  const st = loadState();
  st[itemId(ITEMS[idx])] = val;
  saveState(st);
  if (idx < ITEMS.length - 1) idx++;
  render();
}}
function move(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function clearSaved() {{ if (confirm("Clear saved labels for this annotator?")) {{ localStorage.removeItem(key()); idx = 0; render(); }} }}
function esc(v) {{ return String(v).replaceAll('"', '""'); }}
function exportCsv() {{
  const st = loadState();
  const cols = ["case_id","world","record","sensor_idx","factor","statement","record_text","label"];
  const lines = [cols.join(",")];
  for (const it of ITEMS) {{
    const lab = Object.prototype.hasOwnProperty.call(st, itemId(it)) ? st[itemId(it)] : "";
    lines.push([it.case_id, it.world, it.record, it.sensor_idx, it.factor, it.statement, it.record_text, lab].map(v => '"' + esc(v) + '"').join(","));
  }}
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels_" + document.getElementById("who").value + ".csv";
  a.click();
}}
function render() {{
  const st = loadState();
  const done = ITEMS.filter(it => Object.prototype.hasOwnProperty.call(st, itemId(it))).length;
  document.getElementById("prog").max = ITEMS.length;
  document.getElementById("prog").value = done;
  document.getElementById("status").textContent = done + " / " + ITEMS.length + " labelled (item " + (idx + 1) + ")";
  const it = ITEMS[idx];
  const cur = st[itemId(it)];
  document.getElementById("box").innerHTML = `
    <div class="meta">Case #${{it.case_id}} &middot; World: ${{it.world}} &middot; Record: <strong>${{it.record}}</strong></div>
    <div class="record">${{it.record_text || "<em>[Record missing / not kept]</em>"}}</div>
    <div class="stmt">Statement: ${{it.statement}}</div>
    <div class="row">
      <button class="${{cur === 1 ? 'active' : ''}}" onclick="setLabel(1)">1 &mdash; Supports breach</button>
      <button class="${{cur === 0 ? 'active' : ''}}" onclick="setLabel(0)">0 &mdash; Contradicts breach</button>
      <button class="${{cur === -1 ? 'active' : ''}}" onclick="setLabel(-1)">-1 &mdash; Not stated</button>
    </div>`;
}}
document.getElementById("who").addEventListener("change", () => {{ idx = 0; render(); }});
render();
</script>
</body>
</html>
"""


def prepare_bundle(out_dir: Path = DEFAULT_DIR, n: int = 100, seed: int = 42) -> dict:
    """Create blind CSVs + offline HTML labeller + sealed answer_key.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    world_names = list(WORLDS.keys())
    counts = {w: n // len(world_names) + (1 if i < n % len(world_names) else 0) for i, w in enumerate(world_names)}

    items: list[dict] = []
    answer_key: dict[str, dict] = {}
    case_id = 1
    for w_name in world_names:
        world = WORLDS[w_name]
        drawn = draw(world, counts[w_name], rng=rng)
        for row_i in range(counts[w_name]):
            sig = drawn.signal[row_i]
            recs = write_records(world, sig, rng)
            cid = f"C{case_id:03d}"
            case_id += 1
            answer_key[cid] = {
                "world": w_name,
                "state": int(drawn.state[row_i]),
                "loss_share": float(drawn.loss_share[row_i]),
                "signal": [int(v) for v in sig],
            }
            for s_idx, sensor in enumerate(world.sensors):
                asked = questions(world, sensor.record)
                items.append({
                    "case_id": cid,
                    "world": w_name,
                    "record": sensor.record,
                    "sensor_idx": s_idx,
                    "factor": sensor.factor,
                    "statement": asked[sensor.factor],
                    "record_text": recs.get(sensor.record, ""),
                    "label": "",
                })

    order_a = rng.permutation(len(items)).tolist()
    order_b = rng.permutation(len(items)).tolist()
    for name, order in (("annotator_a.csv", order_a), ("annotator_b.csv", order_b)):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=LABEL_FIELDS)
            writer.writeheader()
            for i in order:
                writer.writerow(items[i])

    (out_dir / "labeller.html").write_text(_render_html([items[i] for i in order_a]), encoding="utf-8")
    meta = {
        "status": "awaiting_two_human_annotators",
        "note": "SYNTHETIC J3 TEXTS — labels must come from two real human annotators.",
        "seed": seed,
        "cases": n,
        "world_counts": counts,
        "items": len(items),
        "answers": answer_key,
    }
    (out_dir / "answer_key.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {k: v for k, v in meta.items() if k != "answers"}


def _read_labels(path: Path) -> dict[tuple[str, int], int]:
    out: dict[tuple[str, int], int] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw = row["label"].strip()
            if raw == "":
                raise ValueError(f"Unlabelled row in {path}: {row['case_id']} sensor {row['sensor_idx']}")
            val = int(raw)
            if val not in (-1, 0, 1):
                raise ValueError(f"Invalid label {val} in {path}: must be -1, 0, or 1")
            out[(row["case_id"], int(row["sensor_idx"]))] = val
    return out


def evaluate_labels(path_a: Path, path_b: Path, answer_key_path: Path, train_n: int = 300) -> dict:
    """Compute human-human agreement and MandateCourt accuracy using human vs ground-truth signals."""
    la, lb = _read_labels(path_a), _read_labels(path_b)
    if set(la) != set(lb):
        raise ValueError("Annotator A and B CSVs must cover the exact same (case_id, sensor_idx) pairs.")
    key = json.loads(answer_key_path.read_text(encoding="utf-8"))
    answers = key["answers"]

    keys = sorted(la)
    va = [la[k] for k in keys]
    vb = [lb[k] for k in keys]
    vt = [answers[cid]["signal"][s_idx] for cid, s_idx in keys]

    exact_ab = sum(x == y for x, y in zip(va, vb)) / len(keys)
    obs_pairs = [(x, y) for x, y in zip(va, vb) if x >= 0 and y >= 0]
    by_world: dict[str, dict] = {}

    for w_name, world in WORLDS.items():
        w_keys = [(cid, s) for cid, s in keys if answers[cid]["world"] == w_name]
        if not w_keys:
            continue
        wa = [la[k] for k in w_keys]
        wb = [lb[k] for k in w_keys]
        wt = [answers[cid]["signal"][s] for cid, s in w_keys]
        train = draw(world, train_n, rng=0)
        beliefs = learn(world, train.state, train.signal)
        cids = sorted({cid for cid, _ in w_keys})
        states = np.array([answers[cid]["state"] for cid in cids], dtype=int)
        loss_share = np.array([answers[cid]["loss_share"] for cid in cids], dtype=float)
        sig_true = np.array([answers[cid]["signal"] for cid in cids], dtype=int)
        sig_a = np.array([[la[(cid, j)] for j in range(len(world.sensors))] for cid in cids], dtype=int)
        sig_b = np.array([[lb[(cid, j)] for j in range(len(world.sensors))] for cid in cids], dtype=int)
        sig_agree = np.where(sig_a == sig_b, sig_a, -1)

        mc_table = main_cause(fault_table(world))

        def score(sig_mat):
            r = judge(world, beliefs, sig_mat, loss_share)
            return round(float(mc_table[states, r.cause].mean()), 4)

        by_world[w_name] = {
            "cases": len(cids),
            "items": len(w_keys),
            "exact_agreement_ab": round(sum(x == y for x, y in zip(wa, wb)) / len(w_keys), 4),
            "kappa_ab_3class": None if (k3 := cohen_kappa(wa, wb)) is None else round(k3, 4),
            "accuracy_a_vs_truth": round(sum(x == y for x, y in zip(wa, wt)) / len(w_keys), 4),
            "accuracy_b_vs_truth": round(sum(x == y for x, y in zip(wb, wt)) / len(w_keys), 4),
            "court_acc_true_signal": score(sig_true),
            "court_acc_human_a": score(sig_a),
            "court_acc_human_b": score(sig_b),
            "court_acc_consensus_else_missing": score(sig_agree),
        }

    k_all = cohen_kappa(va, vb, (-1, 0, 1))
    k_obs = cohen_kappa([x for x, _ in obs_pairs], [y for _, y in obs_pairs], (0, 1))
    return {
        "status": "evaluated",
        "items": len(keys),
        "exact_agreement_ab": round(exact_ab, 4),
        "cohen_kappa_3class": None if k_all is None else round(k_all, 4),
        "cohen_kappa_observed_01": None if k_obs is None else round(k_obs, 4),
        "accuracy_a_vs_truth": round(sum(x == y for x, y in zip(va, vt)) / len(keys), 4),
        "accuracy_b_vs_truth": round(sum(x == y for x, y in zip(vb, vt)) / len(keys), 4),
        "by_world": by_world,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    p_prep.add_argument("--n", type=int, default=100)
    p_prep.add_argument("--seed", type=int, default=42)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--a", type=Path, required=True)
    p_eval.add_argument("--b", type=Path, required=True)
    p_eval.add_argument("--key", type=Path, default=DEFAULT_DIR / "answer_key.json")
    p_eval.add_argument("--out", type=Path, default=ROOT / "results" / "s2_agreement.json")

    args = ap.parse_args()
    if args.cmd == "prepare":
        summary = prepare_bundle(args.out_dir, args.n, args.seed)
        print(json.dumps(summary, indent=2))
    else:
        report = evaluate_labels(args.a, args.b, args.key)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
