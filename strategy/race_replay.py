"""Replay real races and estimate what a different strategy call would have done.

The real race is the baseline: a driver's actual elapsed time at every lap,
from FastF1 timing (data/race_replay_*.json|csv.gz, built by
data_pipeline/build_replay_data.py). For an alternative strategy only the
*difference* is modelled:

    alternative elapsed(lap) = actual elapsed(lap)
        + sum over laps so far of (tyre effect of alternative − tyre effect of actual)
        + modelled cost of the alternative's stops − modelled cost of the actual stops

* Tyre effects come from the lap-time model's tyre & fuel part
  (strategy.lap_model.tyre_effect). Base pace is identical for both
  strategies, so it cancels exactly.
* On safety car / VSC / red flag laps tyre pace does not matter, so those laps
  add no difference, and a stop made under them is cheaper: SC_PIT_FACTOR
  (safety car, red flag) or VSC_PIT_FACTOR of a green-flag stop.
* Pit loss defaults to the value measured from that race's green-flag stops.
* Choosing the strategy the team actually ran reproduces the real race exactly.

Not modelled: traffic, track position, other drivers reacting, tyre warm-up.
"""

from __future__ import annotations

import itertools
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from strategy.lap_model import (
    DRY_COMPOUNDS,
    ROOT,
    ModelNotAvailable,
    load_models,
    normalise_race_name,
    track_coefficients,
    tyre_effect,
)

LAPS_PATH = ROOT / "data" / "race_replay_laps.csv.gz"
META_PATH = ROOT / "data" / "race_replay_meta.json"
SC_PIT_FACTOR = 0.5   # field is bunched and slow: roughly half a normal stop
VSC_PIT_FACTOR = 0.6  # everyone slows by a fixed delta: saves a bit less


class ReplayNotFound(LookupError):
    """Unknown race or driver."""


@lru_cache(maxsize=1)
def _load():
    if not LAPS_PATH.exists() or not META_PATH.exists():
        raise ModelNotAvailable(
            "Race replay data not found. Run: python data_pipeline/build_replay_data.py"
        )
    with open(META_PATH, encoding="utf-8") as f:
        races = {r["race_key"]: r for r in json.load(f)["races"]}
    laps = pd.read_csv(LAPS_PATH)
    return races, {k: g.reset_index(drop=True) for k, g in laps.groupby(["race_key", "driver"])}


def list_races() -> list[dict]:
    races, _ = _load()
    keys = ("race_key", "year", "name", "date", "laps", "wet", "pit_loss_s",
            "sc_laps", "vsc_laps", "red_laps")
    return [{k: r[k] for k in keys} | {"winner": r["drivers"][0]["code"]} for r in races.values()]


def get_race(race_key: str) -> dict:
    races, _ = _load()
    if race_key not in races:
        raise ReplayNotFound(f"Unknown race '{race_key}'. See GET /replay/races.")
    return races[race_key]


def driver_laps(race_key: str, code: str) -> pd.DataFrame:
    get_race(race_key)
    _, laps = _load()
    key = (race_key, code.upper())
    if key not in laps:
        raise ReplayNotFound(f"No laps for driver '{code}' in {race_key}.")
    return laps[key]


def actual_stints(laps: pd.DataFrame) -> list[dict]:
    out = []
    for _, g in laps.groupby("stint", sort=True):
        out.append({
            "compound": str(g["compound"].iloc[0]),
            "laps": int(len(g)),
            "start_age": int(max(1, g["tyre_life"].iloc[0])),
        })
    return out


def race_detail(race_key: str) -> dict:
    race = get_race(race_key)
    drivers = []
    for d in race["drivers"]:
        laps = driver_laps(race_key, d["code"])
        drivers.append(d | {
            "stints": actual_stints(laps),
            "pit_laps": laps.loc[laps["pit_in"] & (laps["lap"] < laps["lap"].max()), "lap"].tolist(),
            "elapsed_s": laps["elapsed_s"].round(3).tolist(),
            "what_if_available": bool(d["finished"] and d["dry_only"] and not race["wet"]),
        })
    return {k: v for k, v in race.items() if k != "drivers"} | {"drivers": drivers}


# --------------------------------------------------------------------------
# Counterfactual
# --------------------------------------------------------------------------

def _plan(stints: list[dict], actual: list[dict]) -> list[tuple[int, str, int]]:
    """(stint number, compound, tyre age) for every lap.

    A stint on the same compound as the team's stint at that position starts
    on the same tyre set (same age), so the team's own strategy replays
    exactly; any other choice starts on new tyres.
    """
    plan = []
    for i, s in enumerate(stints):
        same = i < len(actual) and actual[i]["compound"] == s["compound"]
        age0 = actual[i]["start_age"] if same else 1
        plan += [(i + 1, s["compound"], age0 + k) for k in range(s["laps"])]
    return plan


def _tyre_terms_rows(race: dict, lap, stint, compound, age) -> np.ndarray:
    """Tyre & fuel effect for arbitrary (lap, stint, compound, age) rows."""
    _, tyre = load_models()
    lap = np.asarray(lap, dtype=float)
    rows = pd.DataFrame({
        "lap_number": lap,
        "fuel_lap_from_end": race["laps"] - lap,
        "stint": np.asarray(stint, dtype=float),
        "compound": compound,
        "tyre_life": np.asarray(age, dtype=float),
        "race_name": normalise_race_name(race["name"]),
    })
    return tyre_effect(rows, tyre)


def _tyre_terms(race: dict, laps: pd.DataFrame, plan) -> np.ndarray:
    return _tyre_terms_rows(
        race, laps["lap"].to_numpy(), [p[0] for p in plan], [p[1] for p in plan], [p[2] for p in plan]
    )


def _pit_cost(laps: pd.DataFrame, pit_loss: float, hindsight: bool = True) -> np.ndarray:
    """Cost of a stop at the end of each lap (index 0 = lap 1).

    A stop is cheap only if the neutralisation is already out on the in-lap,
    when the driver enters the pits. A safety car that appears on the
    out-lap (Pérez, Saudi Arabia 2022) does not help: the time was already
    lost at racing speed. Without hindsight every stop costs the green-flag
    pit loss.
    """
    if not hindsight:
        return np.full(len(laps), pit_loss)
    vsc = laps["vsc"].to_numpy(dtype=bool)
    sc = laps["neutral"].to_numpy(dtype=bool) & ~vsc
    return np.where(sc, pit_loss * SC_PIT_FACTOR,
                    np.where(vsc, pit_loss * VSC_PIT_FACTOR, pit_loss))


def validate(stints: list[dict], n_laps: int) -> list[dict]:
    clean = []
    for i, s in enumerate(stints, start=1):
        compound, laps = str(s["compound"]).upper(), int(s["laps"])
        if compound not in DRY_COMPOUNDS:
            raise ValueError(f"Stint {i}: use one of {', '.join(DRY_COMPOUNDS)}.")
        if laps < 1:
            raise ValueError(f"Stint {i}: laps must be at least 1.")
        clean.append({"compound": compound, "laps": laps})
    if not clean or sum(s["laps"] for s in clean) != n_laps:
        raise ValueError(f"Stint laps must add up to the {n_laps} laps this driver completed.")
    return clean


def _context(race_key: str, code: str):
    race = get_race(race_key)
    info = next((d for d in race["drivers"] if d["code"] == code.upper()), None)
    if info is None:
        raise ReplayNotFound(f"Driver '{code}' did not start {race_key}.")
    if race["wet"]:
        raise ValueError("What-ifs are not available for wet races: the model covers dry tyres only.")
    if not info["finished"]:
        raise ValueError(f"{info['code']} did not finish this race.")
    laps = driver_laps(race_key, code)
    return race, info, laps


def what_if(race_key: str, code: str, stints: list[dict], pit_loss_s: float | None = None,
            rival: str | None = None) -> dict:
    race, info, laps = _context(race_key, code)
    n = len(laps)
    stints = validate(stints, n)
    actual = actual_stints(laps)
    pit_loss = race["pit_loss_s"] if pit_loss_s is None else float(pit_loss_s)

    neutral = laps["neutral"].to_numpy(dtype=bool)
    tyre_alt = _tyre_terms(race, laps, _plan(stints, actual))
    tyre_act = _tyre_terms(race, laps, _plan(actual, actual))
    delta = np.where(neutral, 0.0, tyre_alt - tyre_act)

    cost = _pit_cost(laps, pit_loss)
    alt_pits = list(itertools.accumulate(s["laps"] for s in stints))[:-1]
    act_pits = list(itertools.accumulate(s["laps"] for s in actual))[:-1]
    for p in alt_pits:
        delta[p - 1] += cost[p - 1]
    for p in act_pits:
        delta[p - 1] -= cost[p - 1]

    actual_elapsed = laps["elapsed_s"].to_numpy(dtype=float)
    alt_elapsed = actual_elapsed + np.cumsum(delta)
    gain = float(alt_elapsed[-1] - actual_elapsed[-1])

    result = {
        "race_key": race_key,
        "driver": info["code"],
        "laps": n,
        "pit_loss_s": pit_loss,
        "actual": {"stints": actual, "pit_laps": act_pits, "finish_s": round(float(actual_elapsed[-1]), 3),
                   "finish_pos": info["finish_pos"]},
        "alternative": {"stints": stints, "pit_laps": alt_pits, "finish_s": round(float(alt_elapsed[-1]), 3),
                        "finish_pos": _position(race, info, float(alt_elapsed[-1]))},
        "time_delta_s": round(gain, 3),
        "elapsed_delta_s": [round(float(x), 3) for x in alt_elapsed - actual_elapsed],
        "neutral_laps": laps.loc[laps["neutral"], "lap"].tolist(),
    }
    if rival:
        r_laps = driver_laps(race_key, rival)
        common = min(n, len(r_laps))
        r_el = r_laps["elapsed_s"].to_numpy(dtype=float)[:common]
        result["rival"] = {
            "driver": rival.upper(),
            "actual_gap_s": [round(float(x), 3) for x in actual_elapsed[:common] - r_el],
            "alternative_gap_s": [round(float(x), 3) for x in alt_elapsed[:common] - r_el],
        }
    return result


def _position(race: dict, info: dict, finish_s: float) -> int:
    ahead = sum(
        1 for d in race["drivers"]
        if d["finished"] and d["code"] != info["code"]
        and (d["laps_completed"] > info["laps_completed"]
             or (d["laps_completed"] == info["laps_completed"] and d["finish_s"] < finish_s))
    )
    return ahead + 1


def best_call(race_key: str, code: str, max_stops: int = 3, min_stint_laps: int = 3,
              pit_loss_s: float | None = None, top_n: int = 3, hindsight: bool = True) -> dict:
    """Search every 1..max_stops strategy for this driver in this race and
    return the fastest against what the team did.

    hindsight=True knows when the safety cars and VSCs came out (and times
    stops to them). hindsight=False picks the plan a team could have made
    before the race, assuming green-flag running, then scores it against the
    race as it really happened.
    """
    race, info, laps = _context(race_key, code)
    n = len(laps)
    actual = actual_stints(laps)
    pit_loss = race["pit_loss_s"] if pit_loss_s is None else float(pit_loss_s)
    real_neutral = laps["neutral"].to_numpy(dtype=bool)
    neutral = real_neutral if hindsight else np.zeros(n, dtype=bool)
    cost = _pit_cost(laps, pit_loss, hindsight)
    tyre_act = _tyre_terms(race, laps, _plan(actual, actual))
    base = float(np.where(neutral, 0.0, tyre_act).sum() + cost[[p - 1 for p in
                 itertools.accumulate(s["laps"] for s in actual)][:-1]].sum())

    compounds = list(DRY_COMPOUNDS)
    max_stints = max_stops + 1
    # stint_cost[s, c, start, len]: summed tyre effect (0 on neutral laps)
    stint_cost = np.full((max_stints, len(compounds), n + 2, n + 1), np.inf)
    # One batched model call per (stint, compound): every start lap and age.
    starts = np.concatenate([np.full(n - st + 1, st) for st in range(1, n + 1)])
    ks = np.concatenate([np.arange(1, n - st + 2) for st in range(1, n + 1)])
    lap_idx = starts + ks - 2  # 0-based lap of each row
    for s in range(max_stints):
        for c, comp in enumerate(compounds):
            same = s < len(actual) and actual[s]["compound"] == comp
            age0 = actual[s]["start_age"] if same else 1
            terms = _tyre_terms_rows(race, lap_idx + 1, np.full(len(ks), s + 1), comp, age0 + ks - 1)
            terms = np.where(neutral[lap_idx], 0.0, terms)
            pos = 0
            for start in range(1, n + 1):
                k = n - start + 1
                stint_cost[s, c, start, 1:k + 1] = np.cumsum(terms[pos:pos + k])
                pos += k

    candidates = []
    for stops in range(1, max_stops + 1):
        pits = np.array(list(itertools.combinations(range(1, n), stops)), dtype=int)
        bounds = np.column_stack([np.zeros(len(pits), dtype=int), pits, np.full(len(pits), n)])
        lengths = np.diff(bounds, axis=1)
        ok = lengths.min(axis=1) >= min_stint_laps
        bounds, lengths, pits = bounds[ok], lengths[ok], pits[ok]
        if not len(lengths):
            continue
        pit_total = cost[pits - 1].sum(axis=1)
        for order in itertools.product(range(len(compounds)), repeat=stops + 1):
            names = tuple(compounds[i] for i in order)
            if len(set(names)) < 2:
                continue
            totals = pit_total + sum(
                stint_cost[s, order[s], bounds[:, s] + 1, lengths[:, s]] for s in range(stops + 1)
            )
            b = int(np.argmin(totals))
            candidates.append((float(totals[b]) - base, names, [int(x) for x in lengths[b]]))

    candidates.sort(key=lambda c: c[0])
    results = []
    for _, names, lengths in candidates[:top_n]:
        stints = [{"compound": c, "laps": l} for c, l in zip(names, lengths)]
        # Always score against the race as it really happened.
        real = what_if(race_key, code, stints, pit_loss)
        results.append({
            "stints": stints,
            "pit_laps": real["alternative"]["pit_laps"],
            "time_delta_s": real["time_delta_s"],
            "finish_pos": real["alternative"]["finish_pos"],
        })
    results.sort(key=lambda r: r["time_delta_s"])
    return {"race_key": race_key, "driver": info["code"], "pit_loss_s": pit_loss,
            "hindsight": hindsight,
            "actual": {"stints": actual, "finish_pos": info["finish_pos"]}, "best": results}


def track_tyres(race_key: str) -> dict:
    _, tyre = load_models()
    tc = track_coefficients(tyre, get_race(race_key)["name"])
    return {c: {"pace_vs_hard_s": round(tc.get(f"is_{c}", 0.0), 4),
                "degradation_s_per_lap": round(tc[f"age_{c}"], 5)} for c in DRY_COMPOUNDS} | {
        "stint1_s": round(tc["stint1"], 4)}
