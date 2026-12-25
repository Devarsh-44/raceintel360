"""Tests for the lap-time model, strategy simulator/optimiser and API.

Run from the project root:  python -m pytest tests
Requires the trained model files in models/ (python scripts/train_model.py).
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from strategy.lap_model import clean_laps, load_models, predict_laps, track_coefficients
from strategy.strategy_simulator import RaceContext, optimise, simulate

client = TestClient(app)
BAHRAIN = RaceContext(year=2023, race_name="Bahrain Grand Prix", driver_code="VER", total_laps=57)


def lap(**overrides):
    row = {
        "year": 2023, "race_name": "Bahrain Grand Prix", "driver_code": "VER",
        "position": 1, "lap_number": 20, "fuel_lap_from_end": 37, "stint": 2,
        "compound": "MEDIUM", "tyre_life": 5,
    }
    row.update(overrides)
    return row


# ------------------------------------------------------------------ model

def test_compound_driver_and_track_change_prediction():
    """Regression test: the old simulator one-hot encoded a single row with
    drop_first=True, which zeroed every category, so compound, driver and
    track had no effect on predictions."""
    base = predict_laps([lap()])[0]
    assert predict_laps([lap(compound="SOFT")])[0] != base
    assert predict_laps([lap(driver_code="SAR")])[0] != base
    assert abs(predict_laps([lap(race_name="Monaco Grand Prix")])[0] - base) > 5


def test_tyre_physics_is_sensible():
    _, tyre = load_models()
    g = tyre["global"]
    assert g["is_SOFT"] < g["is_MEDIUM"] < 0, "fresh softs fastest, hards slowest"
    assert g["age_SOFT"] > g["age_MEDIUM"] > g["age_HARD"] > 0, "softs degrade fastest"
    assert 0.02 < g["fuel"] < 0.08, "fuel effect in the realistic range"
    for race in tyre["per_track"]:
        coefs = track_coefficients(tyre, race)
        assert all(coefs[f"age_{c}"] > 0 for c in ("SOFT", "MEDIUM", "HARD")), race


def test_older_tyres_and_more_fuel_are_slower():
    new, old = predict_laps([lap(tyre_life=2), lap(tyre_life=20)])
    assert old > new
    light, heavy = predict_laps([lap(fuel_lap_from_end=5), lap(fuel_lap_from_end=50)])
    assert heavy > light


def test_clean_laps_removes_duplicates():
    row = dict(race_id=1, driver_id=1, driver_code="VER", year=2023, round=1,
               race_name="Bahrain Grand Prix", stint=1, compound="SOFT",
               position=1, pit_stop=0, lap_time_secs=95.0)
    raw = pd.DataFrame(
        [{**row, "lap_number": n, "tyre_life": n} for n in range(1, 11)] * 2
    )
    clean = clean_laps(raw)
    assert clean["lap_number"].is_unique
    assert clean["lap_in_stint"].max() == 10  # not 20 from double counting


# -------------------------------------------------------------- simulator

def test_simulate_counts_every_lap_and_pit_loss():
    stints = [{"compound": "MEDIUM", "laps": 27}, {"compound": "HARD", "laps": 30}]
    res = simulate(BAHRAIN, stints)
    assert len(res.lap_times) == 57
    assert res.pit_laps == [27]
    assert res.rule_compliant

    no_pit_loss = simulate(RaceContext(**{**BAHRAIN.__dict__, "pit_loss_s": 0.0}), stints)
    assert res.total_time_s - no_pit_loss.total_time_s == pytest.approx(22.0, abs=1e-6)


def test_simulate_rejects_wrong_distance_and_compound():
    with pytest.raises(ValueError, match="add up"):
        simulate(BAHRAIN, [{"compound": "SOFT", "laps": 20}, {"compound": "HARD", "laps": 20}])
    with pytest.raises(ValueError, match="compound"):
        simulate(BAHRAIN, [{"compound": "ULTRASOFT", "laps": 57}])


def test_single_compound_is_flagged():
    res = simulate(BAHRAIN, [{"compound": "HARD", "laps": 30}, {"compound": "HARD", "laps": 27}])
    assert not res.rule_compliant and res.warnings


# -------------------------------------------------------------- optimiser

def test_optimiser_result_matches_simulator():
    best = optimise(BAHRAIN, max_stops=2, top_n=3)
    assert [r["gap_to_best_s"] for r in best] == sorted(r["gap_to_best_s"] for r in best)
    top = best[0]
    assert sum(s["laps"] for s in top["stints"]) == 57
    sim = simulate(BAHRAIN, top["stints"])
    assert sim.total_time_s == pytest.approx(top["total_time_s"], abs=0.01)


def test_optimiser_beats_hand_picked_strategies():
    best = optimise(BAHRAIN, max_stops=2, min_stint_laps=5, top_n=1)[0]
    for stints in (
        [{"compound": "MEDIUM", "laps": 27}, {"compound": "HARD", "laps": 30}],
        [{"compound": "SOFT", "laps": 15}, {"compound": "MEDIUM", "laps": 20},
         {"compound": "HARD", "laps": 22}],
    ):
        assert best["total_time_s"] <= simulate(BAHRAIN, stints).total_time_s + 1e-6


def test_high_pit_loss_favours_fewer_stops():
    cheap = optimise(RaceContext(**{**BAHRAIN.__dict__, "pit_loss_s": 5.0}), top_n=1)[0]
    costly = optimise(RaceContext(**{**BAHRAIN.__dict__, "pit_loss_s": 45.0}), top_n=1)[0]
    assert costly["stops"] <= cheap["stops"]


# -------------------------------------------------------------------- API

RACE = {"year": 2023, "race_name": "Bahrain Grand Prix", "driver_code": "VER", "total_laps": 57}


def test_api_simulate():
    body = {**RACE, "strategies": [
        {"name": "one_stop", "stints": [{"compound": "MEDIUM", "laps": 27},
                                        {"compound": "HARD", "laps": 30}]},
        {"name": "two_stop", "stints": [{"compound": "SOFT", "laps": 15},
                                        {"compound": "MEDIUM", "laps": 20},
                                        {"compound": "HARD", "laps": 22}]},
    ]}
    r = client.post("/strategy/simulate", json=body)
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 2 and results[0]["gap_to_best_s"] == 0
    assert len(results[0]["lap_times"]) == 57


def test_api_simulate_bad_distance_is_422():
    body = {**RACE, "strategies": [
        {"name": "short", "stints": [{"compound": "SOFT", "laps": 10},
                                     {"compound": "HARD", "laps": 10}]}]}
    assert client.post("/strategy/simulate", json=body).status_code == 422


def test_api_optimize():
    r = client.post("/strategy/optimize", json={**RACE, "top_n": 3})
    assert r.status_code == 200, r.text
    assert len(r.json()["results"]) == 3


def test_api_unknown_track_warns():
    r = client.post("/strategy/optimize", json={**RACE, "race_name": "Made Up Grand Prix"})
    assert r.status_code == 200
    assert r.json()["warnings"]


def test_api_tyre_degradation_and_model_info():
    r = client.get("/strategy/tyre-degradation", params={"race_name": "Bahrain Grand Prix"})
    assert r.status_code == 200, r.text
    assert set(r.json()["curves"]) == {"SOFT", "MEDIUM", "HARD"}
    info = client.get("/model/info").json()
    assert "within_race_mae_s" in info["metrics"]


def test_api_ai_strategy_without_openai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    body = {**RACE, "round_number": 1, "strategies": [
        {"name": "one_stop", "stints": [{"compound": "MEDIUM", "laps": 27},
                                        {"compound": "HARD", "laps": 30}]}]}
    r = client.post("/ai/strategy", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["best_strategy"] == "one_stop"


# ------------------------------------------------------------ race replay

from strategy.race_replay import best_call, race_detail, what_if  # noqa: E402

BAH23 = "2023-bahrain-grand-prix"


def _team_strategy(race_key, code):
    d = next(x for x in race_detail(race_key)["drivers"] if x["code"] == code)
    return [{"compound": s["compound"], "laps": s["laps"]} for s in d["stints"]]


def test_replay_classification_matches_real_result():
    top = [d["code"] for d in race_detail(BAH23)["drivers"][:5]]
    assert top == ["VER", "PER", "ALO", "SAI", "HAM"]


def test_team_strategy_replays_the_real_race_exactly():
    for code in ("VER", "ALO", "HAM"):
        res = what_if(BAH23, code, _team_strategy(BAH23, code))
        assert res["time_delta_s"] == 0
        assert max(abs(x) for x in res["elapsed_delta_s"]) == 0


def test_extra_stop_costs_time_and_rival_gap_is_reported():
    team = _team_strategy(BAH23, "ALO")  # S-H-H, two stops
    three = team[:-1] + [{"compound": "HARD", "laps": 10},
                         {"compound": "SOFT", "laps": team[-1]["laps"] - 10}]
    res = what_if(BAH23, "ALO", three, rival="PER")
    assert res["time_delta_s"] > 10
    assert len(res["rival"]["alternative_gap_s"]) == res["laps"]


def test_safety_car_stop_is_cheaper():
    """Saudi Arabia 2022: Pérez pitted on lap 15, one lap before the safety car."""
    race = "2022-saudi-arabian-grand-prix"
    early = what_if(race, "PER", [{"compound": "MEDIUM", "laps": 15}, {"compound": "HARD", "laps": 35}])
    under_sc = what_if(race, "PER", [{"compound": "MEDIUM", "laps": 17}, {"compound": "HARD", "laps": 33}])
    assert early["time_delta_s"] == 0
    assert under_sc["time_delta_s"] < -5


def test_best_call_never_worse_with_hindsight():
    hind = best_call(BAH23, "ALO", hindsight=True)["best"][0]["time_delta_s"]
    planned = best_call(BAH23, "ALO", hindsight=False)["best"][0]["time_delta_s"]
    assert hind <= planned


def test_what_if_rejects_dnf_and_wrong_distance():
    with pytest.raises(ValueError, match="did not finish"):
        what_if(BAH23, "LEC", [{"compound": "HARD", "laps": 39}])
    with pytest.raises(ValueError, match="add up"):
        what_if(BAH23, "ALO", [{"compound": "HARD", "laps": 20}, {"compound": "SOFT", "laps": 20}])


def test_api_replay_endpoints():
    races = client.get("/replay/races").json()["races"]
    assert any(r["race_key"] == BAH23 for r in races)
    detail = client.get(f"/replay/races/{BAH23}").json()
    assert detail["drivers"][0]["code"] == "VER" and "tyres" in detail
    r = client.post("/replay/what-if", json={
        "race_key": BAH23, "driver_code": "ALO", "rival_code": "PER",
        "stints": [{"compound": "SOFT", "laps": 18}, {"compound": "HARD", "laps": 39}]})
    assert r.status_code == 200, r.text
    assert client.get(f"/replay/races/{BAH23}/best-call", params={"driver": "ALO"}).status_code == 200
    assert client.get("/replay/races/1999-nowhere").status_code == 404
    assert client.post("/replay/what-if", json={
        "race_key": BAH23, "driver_code": "LEC",
        "stints": [{"compound": "HARD", "laps": 39}]}).status_code == 422


@pytest.mark.parametrize(
    "origin, allowed",
    [
        ("https://ri360.vercel.app", True),
        ("https://ri360-git-main-someone.vercel.app", True),
        ("http://localhost:5173", True),
        ("https://my-space.hf.space", True),
        ("https://evil.example.com", False),
        ("https://ri360.vercel.app.evil.com", False),
    ],
)
def test_cors_allows_frontends_only(origin, allowed):
    r = client.options(
        "/health",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )
    assert (r.headers.get("access-control-allow-origin") == origin) is allowed
