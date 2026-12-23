"""Acceptance tests for the junior tasks. A test is skipped until its task is started."""
import http.server
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from mandatecourt.evidence import learn
from mandatecourt.simulate import draw
from mandatecourt.worlds import WORLDS

ROOT = Path(__file__).resolve().parents[2]


def attempt(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"{e} not started")


def test_j1_storage_round_trip():
    from mandatecourt.junior.storage import load, save
    db = sqlite3.connect(":memory:")
    a, b = draw(WORLDS["wrong_purchase"], 50, rng=0), draw(WORLDS["false_promise"], 30, rng=1)
    attempt(save, db, "wrong_purchase", a)
    save(db, "false_promise", b)
    for name, want in (("wrong_purchase", a), ("false_promise", b)):
        got = load(db, name)
        np.testing.assert_array_equal(got.state, want.state)
        np.testing.assert_array_equal(got.signal, want.signal)
        np.testing.assert_allclose(got.loss_share, want.loss_share)
        assert got.signal.dtype.kind == got.state.dtype.kind == "i"


@pytest.mark.parametrize("name", ["accuracy_chart", "records_chart"])
def test_j2_charts(tmp_path, name):
    from mandatecourt.junior import charts
    res = json.loads((ROOT / "results/results.json").read_text())
    out = attempt(getattr(charts, name), {k: res[k] for k in WORLDS}, tmp_path / "x.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000


@pytest.mark.parametrize("world", WORLDS.values(), ids=WORLDS.keys())
def test_j3_case_text(world):
    from mandatecourt.junior.case_text import write_records
    rng = np.random.default_rng(0)
    for row in draw(world, 40, rng=2).signal:
        got = attempt(write_records, world, row, rng)
        want = {s.record for s, v in zip(world.sensors, row) if v >= 0}
        assert set(got) == want and all(len(t) > 10 for t in got.values())
        assert not any(f.name in t for f in world.factors if "_" in f.name for t in got.values())
    full = np.ones(len(world.sensors), int)
    assert len({json.dumps(write_records(world, full, rng), sort_keys=True) for _ in range(40)}) >= 10


def test_j4_llm_client(monkeypatch):
    from mandatecourt.junior.llm_client import make_llm
    seen, codes = [], [429, 500, 200]

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(codes.pop(0))
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode())

        def log_message(self, *a):
            pass

    monkeypatch.setattr("time.sleep", lambda s: None)
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = attempt(make_llm, f"http://127.0.0.1:{srv.server_port}", "m", "secret")
        assert llm("hello") == "hi" and len(seen) == 3
        assert seen[-1]["temperature"] == 0 and seen[-1]["messages"] == [{"role": "user", "content": "hello"}]
    finally:
        srv.shutdown()


def test_j5_api():
    from mandatecourt.junior.api import create_app
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    w = WORLDS["wrong_purchase"]
    c = draw(w, 300, rng=0)
    client = TestClient(attempt(create_app, {w.name: learn(w, c.state, c.signal)}))
    body = {"world": w.name, "rulebook": "cardholder_rule", "signal": [1] * len(w.sensors), "loss_share": 1.0}
    assert client.get("/health").json() == {"ok": True}
    assert client.post("/rule", json=body).json()["clause"] in {"CH-1", "CH-2"}
    assert client.post("/rule", json={**body, "world": "x"}).status_code == 404
    assert client.post("/rule", json={**body, "signal": [1]}).status_code == 422
    assert client.post("/rule", json={**body, "signal": [5] * len(w.sensors)}).status_code == 422
