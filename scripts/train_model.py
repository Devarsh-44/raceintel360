"""Train the lap-time model used by the strategy simulator.

Usage (from the project root):
    python scripts/train_model.py

Reads data/lap_model_dataset.csv, cleans it, evaluates on whole races the
model never saw, then fits on all data and writes:
    models/tyre_model.json        tyre & fuel coefficients
    models/lap_time_model.pkl     base pace pipeline (scikit-learn)
    models/lap_model_meta.json    metrics, known drivers/races, versions

See strategy/lap_model.py for how the two parts fit together.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strategy.lap_model import (  # noqa: E402
    BASE_CATEGORICAL,
    BASE_FEATURES,
    BASE_NUMERIC,
    DRY_COMPOUNDS,
    GLOBAL_TERMS,
    META_PATH,
    MODEL_PATH,
    ROOT,
    TARGET,
    TRACK_TERMS,
    TYRE_MODEL_PATH,
    clean_laps,
    predict_with,
    track_coefficients,
    tyre_design,
)

DATA_PATH = ROOT / "data" / "lap_model_dataset.csv"
N_FOLDS = 5
SEED = 42

# Tyre behaviour changed with the 2022 car and tyre regulations; the tyre
# model is fitted on current-era races only. Base pace uses every season.
TYRE_MODEL_FROM_YEAR = 2022
# Ridge penalty pulling per-track compound/degradation terms toward the
# global values. Larger = trust single tracks less.
TRACK_SHRINKAGE = 3000.0
# Per-track degradation never drops below this (s/lap), so the optimiser
# cannot find "free" tyres in a noisy track estimate.
MIN_DEGRADATION = 0.01


# ---------------------------------------------------------------- tyre model

def _within(X: pd.DataFrame, keys: list[pd.Series]) -> pd.DataFrame:
    """Subtract each race-driver's mean: removes car/driver/track level."""
    return X - X.groupby(keys).transform("mean")


def fit_tyre_model(df: pd.DataFrame) -> dict:
    d = df[df["year"] >= TYRE_MODEL_FROM_YEAR]
    keys = [d["race_id"], d["driver_id"]]
    X = tyre_design(d)
    # Position is a control only: it soaks up traffic effects so they do
    # not leak into the tyre terms, and is left to the base pace model.
    X_ctrl = X.assign(position=d["position"].astype(float))
    Xw, yw = _within(X_ctrl, keys), _within(d[[TARGET]], keys)[TARGET]
    coef, *_ = np.linalg.lstsq(Xw.values, yw.values, rcond=None)
    global_coef = dict(zip(X_ctrl.columns, coef))
    global_coef.pop("position")

    residual = yw - Xw.values @ coef
    per_track = {}
    for race, idx in d.groupby("race_name").groups.items():
        Xt = Xw.loc[idx, TRACK_TERMS].values
        A = Xt.T @ Xt + TRACK_SHRINKAGE * np.eye(len(TRACK_TERMS))
        delta = np.linalg.solve(A, Xt.T @ residual.loc[idx].values)
        adj = dict(zip(TRACK_TERMS, delta))
        for c in DRY_COMPOUNDS:
            term = f"age_{c}"
            floor = MIN_DEGRADATION - global_coef[term]
            adj[term] = max(adj[term], floor)
        per_track[race] = {k: round(float(v), 5) for k, v in adj.items()}

    return {
        "fitted_on_years": f"{TYRE_MODEL_FROM_YEAR}+",
        "reference_compound": "HARD",
        "global": {k: round(float(global_coef[k]), 5) for k in GLOBAL_TERMS},
        "per_track": per_track,
    }


# ----------------------------------------------------------- base pace model

def build_base_pipeline() -> Pipeline:
    encoder = ColumnTransformer(
        [
            ("num", "passthrough", BASE_NUMERIC),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                BASE_CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=400,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=[False] * len(BASE_NUMERIC) + [True] * len(BASE_CATEGORICAL),
        random_state=SEED,
    )
    return Pipeline([("encode", encoder), ("model", model)])


def fit(df: pd.DataFrame):
    from strategy.lap_model import tyre_effect

    tyre = fit_tyre_model(df)
    base_target = df[TARGET] - tyre_effect(df, tyre)
    base = build_base_pipeline().fit(df[BASE_FEATURES], base_target)
    return base, tyre


# ---------------------------------------------------------------- evaluation

def _within_race_mae(err: pd.Series, df: pd.DataFrame) -> float:
    keys = [df["race_id"], df["driver_id"]]
    return float((err - err.groupby(keys).transform("mean")).abs().mean())


def evaluate(df: pd.DataFrame) -> dict:
    """Grouped CV: each fold holds out entire races, so every score is for
    races the model never saw (other seasons of the same track can be seen).
    """
    y = df[TARGET]
    preds = np.empty(len(df))
    baseline = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(df, y, df["race_id"]):
        base, tyre = fit(df.iloc[tr])
        preds[te] = predict_with(base, tyre, df.iloc[te])
        track_median = y.iloc[tr].groupby(df["race_name"].iloc[tr]).median()
        baseline[te] = df["race_name"].iloc[te].map(track_median).fillna(y.iloc[tr].median())

    err = pd.Series(preds - y.values, index=df.index)
    constant = pd.Series(0.0, index=df.index) - y.values
    current_era = (df["year"] >= TYRE_MODEL_FROM_YEAR).values
    return {
        "cv": f"GroupKFold by race, {N_FOLDS} folds",
        "absolute_mae_s": round(float(err.abs().mean()), 3),
        "absolute_mae_s_track_median_baseline": round(
            float(mean_absolute_error(y, baseline)), 3
        ),
        # Strategy decisions depend on differences between laps within a
        # race (compound, tyre age, fuel), not the absolute level.
        "within_race_mae_s": round(_within_race_mae(err, df), 3),
        "within_race_mae_s_2022_plus": round(
            _within_race_mae(err[current_era], df[current_era]), 3
        ),
        "within_race_mae_s_constant_baseline": round(_within_race_mae(constant, df), 3),
    }


# ---------------------------------------------------------------------- main

def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    df = clean_laps(raw)
    print(f"Loaded {len(raw):,} rows -> {len(df):,} clean dry racing laps "
          f"from {df['race_id'].nunique()} races")

    print("Evaluating on held-out races...")
    scores = evaluate(df)
    print(json.dumps(scores, indent=2))

    print("Fitting final model on all data...")
    base, tyre = fit(df)
    g = tyre["global"]
    print("Tyre model (global): fuel {fuel:+.3f} s/lap of fuel | vs HARD: "
          "SOFT {is_SOFT:+.3f} s, MEDIUM {is_MEDIUM:+.3f} s | degradation s/lap: "
          "S {age_SOFT:.3f}, M {age_MEDIUM:.3f}, H {age_HARD:.3f}".format(**g))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(base, MODEL_PATH, compress=3)
    with open(TYRE_MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(tyre, f, indent=2, ensure_ascii=False)

    races = (
        df.groupby("race_name")
        .agg(years=("year", lambda s: sorted(int(v) for v in s.unique())),
             typical_laps=("lap_number", "max"))
        .reset_index()
        .to_dict(orient="records")
    )
    for r in races:
        tc = track_coefficients(tyre, r["race_name"])
        r["tyres"] = {
            c: {
                "pace_vs_hard_s": round(tc.get(f"is_{c}", 0.0), 3),
                "degradation_s_per_lap": round(tc[f"age_{c}"], 4),
            }
            for c in DRY_COMPOUNDS
        }

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_rows": int(len(df)),
        "training_races": int(df["race_id"].nunique()),
        "metrics": scores,
        "tyre_model_global": tyre["global"],
        "drivers": sorted(df["driver_code"].unique().tolist()),
        "races": races,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} ({size_mb:.2f} MB), "
          f"{TYRE_MODEL_PATH.relative_to(ROOT)}, {META_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
