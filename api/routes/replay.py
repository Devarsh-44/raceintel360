"""Race replay routes: real strategies and what-if comparisons."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from strategy.lap_model import ModelNotAvailable
from strategy.race_replay import (
    ReplayNotFound,
    best_call,
    list_races,
    race_detail,
    track_tyres,
    what_if,
)

router = APIRouter()


class Stint(BaseModel):
    compound: str = Field(examples=["HARD"])
    laps: int = Field(ge=1, examples=[20])


class WhatIfRequest(BaseModel):
    race_key: str = Field(examples=["2023-bahrain-grand-prix"])
    driver_code: str = Field(min_length=3, max_length=3, examples=["ALO"])
    stints: list[Stint] = Field(min_length=1, max_length=6)
    pit_loss_s: float | None = Field(None, ge=0, le=60, description="Defaults to the value measured in this race.")
    rival_code: str | None = Field(None, min_length=3, max_length=3, examples=["PER"])


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ReplayNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/replay/races", tags=["Race Replay"])
def races():
    """Every race with replay data (2019–2023), with safety-car laps and the
    pit loss measured from that race's green-flag stops."""
    return {"races": _run(list_races)}


@router.get("/replay/races/{race_key}", tags=["Race Replay"])
def race(race_key: str):
    """Classification, each driver's real strategy and elapsed time per lap."""
    detail = _run(race_detail, race_key)
    detail["tyres"] = _run(track_tyres, race_key)
    return detail


@router.post("/replay/what-if", tags=["Race Replay"])
def replay_what_if(req: WhatIfRequest):
    """Estimate how a driver would have finished on a different strategy.

    The real race is the baseline; only the effect of the different tyres
    and stops is modelled, including cheaper stops under safety cars. The
    team's own strategy returns the real result exactly. Traffic and other
    drivers' reactions are not modelled.
    """
    return _run(
        what_if, req.race_key, req.driver_code, [s.model_dump() for s in req.stints],
        req.pit_loss_s, req.rival_code,
    )


@router.get("/replay/races/{race_key}/best-call", tags=["Race Replay"])
def replay_best_call(
    race_key: str,
    driver: str = Query(..., min_length=3, max_length=3),
    hindsight: bool = Query(True, description="Know when safety cars came out."),
    max_stops: int = Query(3, ge=1, le=3),
    pit_loss_s: float | None = Query(None, ge=0, le=60),
):
    """The fastest strategy the model finds for this driver in this race,
    scored against what the team actually did."""
    return _run(best_call, race_key, driver, max_stops=max_stops, pit_loss_s=pit_loss_s,
                hindsight=hindsight)
