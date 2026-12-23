"""SQLite persistence helpers for simulated MandateCourt cases."""
import sqlite3

import numpy as np

from mandatecourt.simulate import Cases

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases  (id INTEGER PRIMARY KEY, world TEXT NOT NULL, state INTEGER NOT NULL, loss_share REAL NOT NULL);
CREATE TABLE IF NOT EXISTS signals(case_id INTEGER REFERENCES cases(id), sensor INTEGER NOT NULL, value INTEGER NOT NULL CHECK (value IN (-1,0,1)), PRIMARY KEY (case_id, sensor));
"""


def save(db: sqlite3.Connection, world: str, cases: Cases) -> None:
    """Save cases and per-sensor signals for `world` in one transaction."""
    db.executescript(SCHEMA)
    state = np.asarray(cases.state)
    signal = np.asarray(cases.signal)
    loss_share = np.asarray(cases.loss_share)
    for i in range(len(state)):
        cur = db.execute(
            "INSERT INTO cases (world, state, loss_share) VALUES (?, ?, ?)",
            (world, int(state[i]), float(loss_share[i])),
        )
        case_id = cur.lastrowid
        db.executemany(
            "INSERT INTO signals (case_id, sensor, value) VALUES (?, ?, ?)",
            [(case_id, j, int(signal[i, j])) for j in range(signal.shape[1])],
        )
    db.commit()


def load(db: sqlite3.Connection, world: str) -> Cases:
    """Load all cases for `world`, ordered by row id."""
    rows = db.execute(
        "SELECT id, state, loss_share FROM cases WHERE world = ? ORDER BY id",
        (world,),
    ).fetchall()
    if not rows:
        return Cases(
            np.empty(0, dtype=int),
            np.empty((0, 0), dtype=int),
            np.empty(0, dtype=float),
        )
    row_index = {case_id: i for i, (case_id, _, _) in enumerate(rows)}
    sig_rows = db.execute(
        "SELECT s.case_id, s.sensor, s.value "
        "FROM signals s JOIN cases c ON c.id = s.case_id "
        "WHERE c.world = ? ORDER BY s.case_id, s.sensor",
        (world,),
    ).fetchall()
    n_sensors = max((sensor for _, sensor, _ in sig_rows), default=-1) + 1
    signal = np.full((len(rows), n_sensors), -1, dtype=int)
    for case_id, sensor, value in sig_rows:
        signal[row_index[case_id], sensor] = value
    state = np.array([state_val for _, state_val, _ in rows], dtype=int)
    loss_share = np.array([loss_val for _, _, loss_val in rows], dtype=float)
    return Cases(state, signal, loss_share)
