"""Build the race replay dataset from the FastF1 cache in cache/.

Usage (from the project root):
    python data_pipeline/build_replay_data.py

Works fully offline: every race session in cache/ is loaded from FastF1's
own cached files. Writes
    data/race_replay_laps.csv.gz   one row per driver per lap
    data/race_replay_meta.json     races, drivers, safety-car laps, pit loss

The API (strategy/race_replay.py) reads only these two files, so FastF1 is
needed to rebuild the data, not to serve it.
"""

from __future__ import annotations

import json
import pickle
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"
OUT_LAPS = ROOT / "data" / "race_replay_laps.csv.gz"
OUT_META = ROOT / "data" / "race_replay_meta.json"

# FastF1 track status codes: 4 safety car, 5 red flag, 6/7 virtual safety car.
SC_CODES, VSC_CODES, RED_CODES = set("4"), set("67"), set("5")
DRY = {"SOFT", "MEDIUM", "HARD"}


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


DEFAULT_PIT_LOSS_S = 22.0
PLAUSIBLE_PIT_LOSS = (14.0, 35.0)


def fill_pit_loss(races: list[dict]) -> None:
    """Replace missing or implausible measurements (red flags, races that
    were mostly behind the safety car) with the circuit's median from other
    seasons, or the default."""
    from strategy.lap_model import normalise_race_name

    lo, hi = PLAUSIBLE_PIT_LOSS
    good = {}
    for r in races:
        v = r["pit_loss_s"]
        r["pit_loss_measured"] = v is not None and lo <= v <= hi
        if r["pit_loss_measured"]:
            good.setdefault(normalise_race_name(r["name"]), []).append(v)
    for r in races:
        if not r["pit_loss_measured"]:
            same_track = good.get(normalise_race_name(r["name"]))
            r["pit_loss_s"] = round(float(np.median(same_track)), 2) if same_track else DEFAULT_PIT_LOSS_S


def load_session(race_dir: Path):
    """Load a cached race session without network access.

    FastF1 normally looks up the event in the season schedule, which is not
    cached, so the Event is rebuilt from the cached session info instead.
    """
    import fastf1
    from fastf1.core import Session
    from fastf1.events import Event

    info = pickle.load(open(race_dir / "session_info.ff1pkl", "rb"))["data"]
    year = int(race_dir.parent.parent.name)
    event_date, name = race_dir.parent.name[:10], race_dir.parent.name[11:].replace("_", " ")
    start = pd.Timestamp(info["StartDate"])
    fields = {
        "RoundNumber": 0,
        "Country": info.get("Meeting", {}).get("Country", {}).get("Name", ""),
        "Location": info.get("Meeting", {}).get("Location", ""),
        "OfficialEventName": info.get("Meeting", {}).get("OfficialName", name),
        "EventDate": pd.Timestamp(event_date),
        "EventName": name,
        "EventFormat": "conventional",
        "F1ApiSupport": True,
        "Session5": "Race",
        "Session5Date": start,
        "Session5DateUtc": start - pd.to_timedelta(info["GmtOffset"]),
    }
    for i in range(1, 5):
        fields.update({f"Session{i}": "", f"Session{i}Date": pd.NaT, f"Session{i}DateUtc": pd.NaT})
    session = Session(Event(fields, year=year), "Race", f1_api_support=True)
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    return year, name, session


def measure_pit_loss(laps: pd.DataFrame) -> float | None:
    """Median time lost to a green-flag pit stop in this race.

    For each stop: (in-lap + out-lap) minus two of the driver's typical
    green laps around it.
    """
    losses = []
    for _, d in laps.groupby("driver"):
        d = d.set_index("lap")
        for lap in d.index[d["pit_in"]]:
            if lap + 1 not in d.index:
                continue
            pair = d.loc[[lap, lap + 1]]
            if pair["neutral"].any() or pair["lap_time_s"].isna().any():
                continue
            around = d.loc[(d.index >= lap - 4) & (d.index <= lap + 5) & ~d.index.isin([lap, lap + 1])]
            around = around[~around["neutral"] & ~around["pit_in"] & ~around["pit_out"]]
            if len(around) < 3:
                continue
            losses.append(pair["lap_time_s"].sum() - 2 * around["lap_time_s"].median())
    losses = [x for x in losses if 5 < x < 60]
    return round(float(np.median(losses)), 2) if len(losses) >= 3 else None


def extract(race_dir: Path):
    year, name, session = load_session(race_dir)
    raw = session.laps
    race_laps = int(raw["LapNumber"].max())
    race_start = raw.loc[raw["LapNumber"] == 1, "LapStartTime"].min()

    status = raw["TrackStatus"].fillna("").astype(str)
    laps = pd.DataFrame({
        "driver": raw["Driver"],
        "lap": raw["LapNumber"].astype(int),
        "elapsed_s": (raw["Time"] - race_start).dt.total_seconds().round(3),
        "lap_time_s": raw["LapTime"].dt.total_seconds().round(3),
        "stint": raw["Stint"],
        "compound": raw["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
        "tyre_life": raw["TyreLife"],
        "pit_in": raw["PitInTime"].notna(),
        "pit_out": raw["PitOutTime"].notna() & (raw["LapNumber"] > 1),
        "position": raw["Position"],
        "sc": status.map(lambda s: bool(set(s) & SC_CODES)),
        "vsc": status.map(lambda s: bool(set(s) & VSC_CODES)),
        "red": status.map(lambda s: bool(set(s) & RED_CODES)),
    })
    laps = laps.dropna(subset=["elapsed_s", "stint"]).sort_values(["driver", "lap"])
    laps["stint"] = laps["stint"].astype(int)
    laps["neutral"] = laps["sc"] | laps["vsc"] | laps["red"]

    # The last lap of a stint is a pit lap even when PitInTime is missing.
    nxt = laps.groupby("driver")["stint"].shift(-1)
    laps["pit_in"] = laps["pit_in"] | (nxt.notna() & (nxt != laps["stint"]))

    leader_finish = laps.loc[laps["lap"] == race_laps, "elapsed_s"].min()
    by_lap = laps.groupby("lap")
    race_neutral = by_lap["neutral"].mean() > 0.5

    info = session.drivers
    drivers = []
    for code, d in laps.groupby("driver"):
        last = d.iloc[-1]
        num = next((n for n in info if session.get_driver(n)["Abbreviation"] == code), None)
        drv = session.get_driver(num) if num else {}
        dry = d["compound"].isin(DRY).all()
        drivers.append({
            "code": code,
            "name": str(drv.get("FullName", code)).title(),
            "team": str(drv.get("TeamName", "")),
            "colour": "#" + str(drv.get("TeamColor", "888888") or "888888"),
            "laps_completed": int(last["lap"]),
            # Classified finishers take the flag after the leader does.
            "finished": bool(last["elapsed_s"] >= leader_finish - 1e-6),
            "finish_s": float(last["elapsed_s"]),
            "dry_only": bool(dry),
        })
    finishers = sorted(
        (x for x in drivers if x["finished"]), key=lambda x: (-x["laps_completed"], x["finish_s"])
    )
    for pos, x in enumerate(finishers, start=1):
        x["finish_pos"] = pos
    for x in drivers:
        x.setdefault("finish_pos", None)
    drivers.sort(key=lambda x: (x["finish_pos"] is None, x["finish_pos"] or 99, x["code"]))

    wet = (~laps["compound"].isin(DRY | {"UNKNOWN"})).mean() > 0.1
    meta = {
        "race_key": f"{year}-{slug(name)}",
        "year": year,
        "name": name,
        "date": race_dir.parent.name[:10],
        "laps": race_laps,
        "wet": bool(wet),
        "pit_loss_s": measure_pit_loss(laps),
        "sc_laps": sorted(int(l) for l in by_lap["sc"].mean()[lambda s: s > 0.5].index),
        "vsc_laps": sorted(int(l) for l in by_lap["vsc"].mean()[lambda s: s > 0.5].index),
        "red_laps": sorted(int(l) for l in by_lap["red"].mean()[lambda s: s > 0.5].index),
        "neutral_laps": sorted(int(l) for l in race_neutral[race_neutral].index),
        "drivers": drivers,
    }
    laps.insert(0, "race_key", meta["race_key"])
    cols = ["race_key", "driver", "lap", "elapsed_s", "lap_time_s", "stint", "compound",
            "tyre_life", "pit_in", "pit_out", "position", "neutral", "sc", "vsc"]
    return meta, laps[cols]


def main() -> None:
    import fastf1

    warnings.filterwarnings("ignore")
    fastf1.set_log_level("ERROR")
    # The cache was written by a different FastF1 release; its files are
    # still readable, so skip the version check rather than re-download.
    fastf1.Cache.enable_cache(str(CACHE), ignore_version=True)
    fastf1.Cache.offline_mode(True)

    races, frames = [], []
    for race_dir in sorted(CACHE.glob("*/*/*_Race")):
        try:
            meta, laps = extract(race_dir)
        except Exception as exc:  # one broken cache entry should not stop the rest
            print(f"skip {race_dir.relative_to(CACHE)}: {exc}", file=sys.stderr)
            continue
        races.append(meta)
        frames.append(laps)
        print(f"{meta['race_key']:40s} laps {meta['laps']:3d}  pit loss {meta['pit_loss_s']}  "
              f"SC {len(meta['sc_laps'])}  VSC {len(meta['vsc_laps'])}  wet {meta['wet']}")

    races.sort(key=lambda r: r["date"])
    fill_pit_loss(races)
    OUT_LAPS.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(OUT_LAPS, index=False, compression="gzip")
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump({"races": races}, f, indent=1, ensure_ascii=False)
    print(f"Wrote {len(races)} races to {OUT_LAPS.relative_to(ROOT)} "
          f"({OUT_LAPS.stat().st_size / 1e6:.1f} MB) and {OUT_META.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
