"""FastAPI service wrapper around MandateCourt's ruling engine."""
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictInt, field_validator

from mandatecourt.court import explain, judge
from mandatecourt.rules import RULEBOOKS
from mandatecourt.worlds import PARTIES, WORLDS


class RuleRequest(BaseModel):
    world: str
    rulebook: str
    signal: list[StrictInt]
    loss_share: float

    @field_validator("signal")
    @classmethod
    def check_signal_values(cls, values: list[int]) -> list[int]:
        if any(v not in (-1, 0, 1) for v in values):
            raise ValueError("each signal value must be -1, 0, or 1")
        return values


def create_app(beliefs: dict):
    """Build a FastAPI app serving `/health`, `/worlds`, and `/rule` for loaded beliefs."""
    app = FastAPI(title="MandateCourt API")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/worlds")
    def worlds() -> dict:
        out = {}
        for name in beliefs:
            world = WORLDS.get(name)
            if world is None:
                continue
            out[name] = {
                "factors": [
                    {"name": f.name, "party": PARTIES[f.party], "says": f.says}
                    for f in world.factors
                ],
                "sensors": [
                    {"factor": s.factor, "record": s.record}
                    for s in world.sensors
                ],
            }
        return out

    @app.post("/rule")
    def rule(req: RuleRequest) -> dict:
        if req.world not in beliefs or req.world not in WORLDS:
            raise HTTPException(status_code=404, detail=f"Unknown world: {req.world}")
        if req.rulebook not in RULEBOOKS.get(req.world, {}):
            raise HTTPException(status_code=404, detail=f"Unknown rulebook: {req.rulebook}")
        world = WORLDS[req.world]
        if len(req.signal) != len(world.sensors):
            raise HTTPException(
                status_code=422,
                detail=f"signal must have length {len(world.sensors)}",
            )
        ruling = judge(
            world,
            beliefs[req.world],
            np.array([req.signal], dtype=int),
            np.array([req.loss_share], dtype=float),
        )
        return explain(world, ruling, 0, req.rulebook)

    return app
