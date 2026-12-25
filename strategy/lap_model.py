"""Shared definition of the lap-time model: cleaning, features, prediction.

The model has two parts, and predicted lap time = base pace + tyre & fuel:

1. Tyre & fuel model (models/tyre_model.json)
   A fixed-effects linear regression fitted on laps *within* each
   race-driver, so track, car and driver level cancel out. It estimates
   the fuel effect, each dry compound's pace offset and degradation per lap
   (globally, plus shrunk per-track adjustments), and opening-stint traffic.
   Plain coefficients in JSON: easy to inspect, no pickle involved.

2. Base pace model (models/lap_time_model.pkl)
   A gradient-boosted model of the absolute lap time for a given year,
   track, driver and position, trained on lap times with the tyre & fuel
   effects removed.

A plain tree model trained on raw lap times could not separate compound
from fuel load (softs run early on heavy fuel), and predicted soft tyres no
faster than hards. The split above makes those effects explicit.

Training lives in scripts/train_model.py; everything that must match
between training and prediction lives here.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "lap_time_model.pkl"
TYRE_MODEL_PATH = ROOT / "models" / "tyre_model.json"
META_PATH = ROOT / "models" / "lap_model_meta.json"

TARGET = "lap_time_secs"
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS = ("INTERMEDIATE", "WET")

# Base pace model inputs.
BASE_NUMERIC = ["year", "position"]
BASE_CATEGORICAL = ["driver_code", "race_name"]
BASE_FEATURES = BASE_NUMERIC + BASE_CATEGORICAL

# Inputs a caller must provide for each lap.
LAP_INPUTS = [
    "year", "race_name", "driver_code", "position",
    "lap_number", "fuel_lap_from_end", "stint", "compound", "tyre_life",
]

# Tyre & fuel model terms. HARD is the reference compound.
GLOBAL_TERMS = [
    "fuel", "is_SOFT", "is_MEDIUM", "age_SOFT", "age_MEDIUM", "age_HARD",
    "stint1", "early",
]
TRACK_TERMS = ["is_SOFT", "is_MEDIUM", "age_SOFT", "age_MEDIUM", "age_HARD"]
EARLY_LAPS = 8      # opening laps run in a bunched-up field
MAX_TYRE_AGE = 50   # linear degradation is not trusted beyond this

# FastF1 uses different event names for the same circuit across seasons.
RACE_NAME_ALIASES = {
    "Mexican Grand Prix": "Mexico City Grand Prix",
    "Brazilian Grand Prix": "São Paulo Grand Prix",
}

# A lap slower than this multiple of the driver's median lap in that race is
# treated as non-representative (safety car, VSC, traffic, incident).
SLOW_LAP_RATIO = 1.10


def normalise_race_name(name: str) -> str:
    return RACE_NAME_ALIASES.get(name, name)


def clean_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw lap rows into representative green-flag dry racing laps.

    Safe to run on data that was already cleaned (it is idempotent).
    """
    df = df.copy()

    # Each (race, driver, lap) must appear once. The original dataset had
    # ~28k duplicated laps, which also corrupted lap_in_stint.
    df = df.drop_duplicates(["race_id", "driver_id", "lap_number"])

    df = df[df[TARGET].notna() & (df[TARGET] > 0)]
    df = df[df["tyre_life"].notna()]
    df["compound"] = df["compound"].astype(str).str.upper()
    df["race_name"] = df["race_name"].map(normalise_race_name)

    # Pit losses are added separately by the simulator, so the model should
    # learn racing pace only: drop the standing-start lap, in-laps and
    # out-laps (first lap of every stint after the first).
    df = df.sort_values(["race_id", "driver_id", "lap_number"])
    df["lap_in_stint"] = df.groupby(["race_id", "driver_id", "stint"]).cumcount() + 1
    is_out_lap = (df["stint"] > 1) & (df["lap_in_stint"] == 1)
    df = df[(df["lap_number"] > 1) & (df["pit_stop"] == 0) & ~is_out_lap]

    median = df.groupby(["race_id", "driver_id"])[TARGET].transform("median")
    df = df[df[TARGET] < SLOW_LAP_RATIO * median]

    max_laps = df.groupby("race_id")["lap_number"].transform("max")
    df["fuel_lap_from_end"] = max_laps - df["lap_number"]

    # Wet races are excluded: track conditions change lap to lap, which the
    # model has no inputs for.
    wet_race = df.groupby("race_id")["compound"].transform(
        lambda s: s.isin(WET_COMPOUNDS).mean() > 0.1
    )
    df = df[~wet_race & df["compound"].isin(DRY_COMPOUNDS)]

    return df.reset_index(drop=True)


def _prepare(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    missing = [c for c in LAP_INPUTS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing lap inputs: {missing}")
    df["race_name"] = df["race_name"].map(normalise_race_name)
    df["compound"] = df["compound"].astype(str).str.upper()
    df["driver_code"] = df["driver_code"].astype(str).str.upper()
    bad = sorted(set(df["compound"]) - set(DRY_COMPOUNDS))
    if bad:
        raise ValueError(
            f"Unsupported compound(s) {bad}: the model covers dry compounds "
            f"{', '.join(DRY_COMPOUNDS)} only."
        )
    for col in ("year", "position", "lap_number", "fuel_lap_from_end", "stint", "tyre_life"):
        df[col] = df[col].astype(float)
    return df


def tyre_design(df: pd.DataFrame) -> pd.DataFrame:
    """Design matrix of the tyre & fuel model (columns = GLOBAL_TERMS)."""
    age = df["tyre_life"].clip(upper=MAX_TYRE_AGE)
    X = pd.DataFrame(index=df.index)
    X["fuel"] = df["fuel_lap_from_end"]
    for c in ("SOFT", "MEDIUM"):
        X[f"is_{c}"] = (df["compound"] == c).astype(float)
    for c in DRY_COMPOUNDS:
        X[f"age_{c}"] = (df["compound"] == c) * age
    X["stint1"] = (df["stint"] == 1).astype(float)
    X["early"] = (df["lap_number"] <= EARLY_LAPS).astype(float)
    return X[GLOBAL_TERMS].astype(float)


def tyre_effect(df: pd.DataFrame, tyre_model: dict) -> np.ndarray:
    """Seconds added to base pace by fuel, compound, tyre age and traffic."""
    X = tyre_design(df)
    coef = np.array([tyre_model["global"][t] for t in GLOBAL_TERMS])
    effect = X.values @ coef
    per_track = tyre_model.get("per_track", {})
    if per_track:
        adj = np.array(
            [[per_track.get(r, {}).get(t, 0.0) for t in TRACK_TERMS] for r in df["race_name"]]
        )
        effect += (X[TRACK_TERMS].values * adj).sum(axis=1)
    return effect


def track_coefficients(tyre_model: dict, race_name: str) -> dict:
    """Effective compound offsets and degradation at one track."""
    g = dict(tyre_model["global"])
    for t, v in tyre_model.get("per_track", {}).get(normalise_race_name(race_name), {}).items():
        g[t] += v
    return g


class ModelNotAvailable(RuntimeError):
    """Raised when the trained model files are missing or cannot be loaded."""


@lru_cache(maxsize=1)
def load_models():
    """Load (base pace pipeline, tyre model) once per process."""
    if not MODEL_PATH.exists() or not TYRE_MODEL_PATH.exists():
        raise ModelNotAvailable(
            "Trained model not found in models/. Run: python scripts/train_model.py"
        )
    try:
        base = joblib.load(MODEL_PATH)
        with open(TYRE_MODEL_PATH, encoding="utf-8") as f:
            tyre = json.load(f)
    except Exception as exc:  # version mismatch, corrupt file, ...
        raise ModelNotAvailable(f"Could not load model: {exc}") from exc
    return base, tyre


@lru_cache(maxsize=1)
def load_meta() -> dict:
    if not META_PATH.exists():
        return {}
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict_with(base, tyre_model: dict, rows: list[dict] | pd.DataFrame) -> np.ndarray:
    df = _prepare(rows)
    return base.predict(df[BASE_FEATURES]) + tyre_effect(df, tyre_model)


def predict_laps(rows: list[dict] | pd.DataFrame) -> np.ndarray:
    """Predict lap times (seconds) for many laps in one call."""
    base, tyre = load_models()
    return predict_with(base, tyre, rows)
