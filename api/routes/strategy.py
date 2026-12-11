"""Strategy simulation, optimisation and model information routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from strategy.lap_model import (
    DRY_COMPOUNDS,
    ModelNotAvailable,
    load_meta,
    load_models,
    normalise_race_name,
    track_coefficients,
)
from strategy.strategy_simulator import (
    DEFAULT_PIT_LOSS_S,
    RaceContext,
    degradation_curves,
    optimise,
    simulate,
)

router = APIRouter()


class Stint(BaseModel):
    """A single stint: tyre compound and number of laps."""

    compound: str = Field(examples=["MEDIUM"])
    laps: int = Field(ge=1, examples=[27])


class StrategyInput(BaseModel):
    name: str
    stints: list[Stint] = Field(min_length=1)


class RaceInput(BaseModel):
    year: int = Field(ge=2018, le=2030, examples=[2023])
    race_name: str = Field(examples=["Bahrain Grand Prix"])
    driver_code: str = Field(min_length=3, max_length=3, examples=["VER"])
    total_laps: int = Field(ge=10, le=100, examples=[57])
    pit_loss_s: float = Field(DEFAULT_PIT_LOSS_S, ge=0, le=60)
    starting_position: int = Field(1, ge=1, le=20)
    round_number: int | None = Field(None, description="Ignored; kept for compatibility.")

    def context(self) -> RaceContext:
        return RaceContext(
            year=self.year,
            race_name=self.race_name,
            driver_code=self.driver_code.upper(),
            total_laps=self.total_laps,
            pit_loss_s=self.pit_loss_s,
            starting_position=self.starting_position,
        )


class SimulationRequest(RaceInput):
    strategies: list[StrategyInput] = Field(min_length=1, max_length=20)
    include_laps: bool = Field(True, description="Return lap-by-lap times.")


class OptimiseRequest(RaceInput):
    compounds: list[str] = Field(default_factory=lambda: list(DRY_COMPOUNDS))
    max_stops: int = Field(2, ge=1, le=3)
    min_stint_laps: int = Field(8, ge=1)
    max_stint_laps: int | None = Field(None, ge=1)
    require_two_compounds: bool = True
    top_n: int = Field(5, ge=1, le=20)


def _model_warnings(race_name: str, driver_code: str) -> list[str]:
    meta = load_meta()
    warnings = []
    known_races = {r["race_name"] for r in meta.get("races", [])}
    if known_races and normalise_race_name(race_name) not in known_races:
        warnings.append(
            f"'{race_name}' is not in the training data; base pace and tyre "
            "behaviour fall back to averages across all tracks."
        )
    if meta.get("drivers") and driver_code.upper() not in meta["drivers"]:
        warnings.append(f"Driver '{driver_code}' is not in the training data.")
    return warnings


def _run(fn, *args, **kwargs):
    """Map model/validation errors to HTTP errors."""
    try:
        return fn(*args, **kwargs)
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/strategy/simulate", tags=["Strategy"])
def simulate_strategies(req: SimulationRequest):
    """Simulate each strategy and return them fastest first.

    Stint laps must add up to `total_laps`. `pit_loss_s` is the time lost
    per stop versus staying out (roughly 18–30 s depending on the track).
    """
    ctx = req.context()
    results = []
    for strat in req.strategies:
        res = _run(simulate, ctx, [s.model_dump() for s in strat.stints])
        item = {
            "strategy": strat.name,
            "stints": [s.model_dump() for s in strat.stints],
            "total_time_s": round(res.total_time_s, 3),
            "total_time_min": round(res.total_time_s / 60.0, 2),
            "pit_laps": res.pit_laps,
            "rule_compliant": res.rule_compliant,
            "warnings": res.warnings,
        }
        if req.include_laps:
            item["lap_times"] = res.lap_times
        results.append(item)

    results.sort(key=lambda r: r["total_time_s"])
    best = results[0]["total_time_s"]
    for r in results:
        r["gap_to_best_s"] = round(r["total_time_s"] - best, 3)
    return {"results": results, "warnings": _model_warnings(req.race_name, req.driver_code)}


@router.post("/strategy/optimize", tags=["Strategy"])
def optimise_strategy(req: OptimiseRequest):
    """Find the fastest strategies by searching every pit lap and compound
    order with up to `max_stops` stops. Returns the best pit timing for each
    of the `top_n` fastest compound sequences.
    """
    results = _run(
        optimise,
        req.context(),
        compounds=req.compounds,
        max_stops=req.max_stops,
        min_stint_laps=req.min_stint_laps,
        max_stint_laps=req.max_stint_laps,
        require_two_compounds=req.require_two_compounds,
        top_n=req.top_n,
    )
    return {"results": results, "warnings": _model_warnings(req.race_name, req.driver_code)}


@router.get("/strategy/tyre-degradation", tags=["Strategy"])
def tyre_degradation(
    race_name: str = Query(..., examples=["Bahrain Grand Prix"]),
    year: int = Query(2023, ge=2018, le=2030),
    driver_code: str = Query("VER", min_length=3, max_length=3),
    total_laps: int = Query(57, ge=10, le=100),
    start_lap: int = Query(2, ge=1),
    max_age: int = Query(35, ge=1, le=60),
):
    """Predicted lap time against tyre age for each dry compound, for a stint
    starting on `start_lap` (fuel burns off as the stint goes on), plus the
    model's compound offsets and degradation rates at this track.
    """
    if start_lap > total_laps:
        raise HTTPException(status_code=422, detail="start_lap is after the end of the race.")
    ctx = RaceContext(year, race_name, driver_code.upper(), total_laps)
    curves = _run(degradation_curves, ctx, list(DRY_COMPOUNDS), max_age, start_lap)
    _, tyre = _run(load_models)
    coefs = track_coefficients(tyre, race_name)
    return {
        "race_name": race_name,
        "tyres": {
            c: {
                "pace_vs_hard_s": round(coefs.get(f"is_{c}", 0.0), 3),
                "degradation_s_per_lap": round(coefs[f"age_{c}"], 4),
            }
            for c in DRY_COMPOUNDS
        },
        "fuel_effect_s_per_lap": tyre["global"]["fuel"],
        "curves": curves,
        "warnings": _model_warnings(race_name, driver_code),
    }


@router.get("/model/info", tags=["Strategy"])
def model_info():
    """Training metrics, data coverage and per-track tyre estimates."""
    meta = load_meta()
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata not found.")
    return meta
