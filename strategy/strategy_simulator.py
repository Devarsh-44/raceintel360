"""Race strategy simulation and optimisation on top of the lap-time model.

All lap predictions go through strategy.lap_model, which builds features
the same way as training. Each strategy (or the whole optimiser search) is
predicted in one batched model call.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from strategy.lap_model import DRY_COMPOUNDS, WET_COMPOUNDS, predict_laps

VALID_COMPOUNDS = DRY_COMPOUNDS

DEFAULT_PIT_LOSS_S = 22.0


@dataclass
class RaceContext:
    year: int
    race_name: str
    driver_code: str
    total_laps: int
    pit_loss_s: float = DEFAULT_PIT_LOSS_S
    starting_position: int = 1


@dataclass
class SimulationResult:
    total_time_s: float
    lap_times: list[float]
    pit_laps: list[int]
    compounds_used: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def rule_compliant(self) -> bool:
        """F1 dry-race rule: at least two different dry compounds."""
        used = set(self.compounds_used)
        if used & set(WET_COMPOUNDS):
            return True
        return len(used & set(DRY_COMPOUNDS)) >= 2


def validate_stints(stints: list[dict], total_laps: int) -> list[dict]:
    if not stints:
        raise ValueError("A strategy needs at least one stint.")
    clean = []
    for i, s in enumerate(stints, start=1):
        compound = str(s["compound"]).upper()
        laps = int(s["laps"])
        if compound not in VALID_COMPOUNDS:
            raise ValueError(
                f"Stint {i}: unknown compound '{s['compound']}'. "
                f"Use one of {', '.join(VALID_COMPOUNDS)}."
            )
        if laps < 1:
            raise ValueError(f"Stint {i}: laps must be at least 1.")
        clean.append({"compound": compound, "laps": laps})
    covered = sum(s["laps"] for s in clean)
    if covered != total_laps:
        raise ValueError(
            f"Stints cover {covered} laps but the race has {total_laps}. "
            "Stint laps must add up to the race distance."
        )
    return clean


def _lap_row(ctx: RaceContext, lap: int, stint: int, compound: str, tyre_age: int) -> dict:
    return {
        "year": ctx.year,
        "lap_number": lap,
        "fuel_lap_from_end": ctx.total_laps - lap,
        "stint": stint,
        "tyre_life": tyre_age,
        "position": ctx.starting_position,
        "driver_code": ctx.driver_code,
        "compound": compound,
        "race_name": ctx.race_name,
    }


def simulate(ctx: RaceContext, stints: list[dict]) -> SimulationResult:
    """Simulate one strategy. Stint laps must add up to ctx.total_laps.

    Tyres are assumed new at the start of each stint. The pit loss is added
    to the in-lap of each stop.
    """
    stints = validate_stints(stints, ctx.total_laps)

    rows, pit_laps, lap = [], [], 0
    for stint_no, s in enumerate(stints, start=1):
        for age in range(1, s["laps"] + 1):
            lap += 1
            rows.append(_lap_row(ctx, lap, stint_no, s["compound"], age))
        if lap < ctx.total_laps:
            pit_laps.append(lap)

    lap_times = predict_laps(rows).astype(float)
    for p in pit_laps:
        lap_times[p - 1] += ctx.pit_loss_s

    result = SimulationResult(
        total_time_s=float(lap_times.sum()),
        lap_times=[round(float(t), 3) for t in lap_times],
        pit_laps=pit_laps,
        compounds_used=[s["compound"] for s in stints],
    )
    if not result.rule_compliant:
        result.warnings.append(
            "Uses only one dry compound; F1 rules require two in a dry race."
        )
    return result


def simulate_strategy(
    model=None,
    feature_columns=None,
    *,
    year,
    race_name,
    driver_code,
    total_laps,
    stints,
    pit_loss_s=DEFAULT_PIT_LOSS_S,
    starting_position=1,
    round_number=None,
):
    """Backwards-compatible wrapper: returns (total_time, lap_times).

    `model`, `feature_columns` and `round_number` are ignored; the model is
    loaded and cached by strategy.lap_model.
    """
    ctx = RaceContext(year, race_name, driver_code, total_laps, pit_loss_s, starting_position)
    res = simulate(ctx, stints)
    return res.total_time_s, res.lap_times


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------

def _stint_cost_table(ctx: RaceContext, compounds: list[str], max_stints: int) -> np.ndarray:
    """cost[s, c, start, n] = time of an n-lap stint on compound c, as stint
    number s+1, beginning on lap start (1-based). Built from one batched
    prediction of every (stint, compound, lap, tyre age) combination.
    """
    n_laps = ctx.total_laps
    rows, index = [], []
    for s in range(max_stints):
        for c, compound in enumerate(compounds):
            for lap in range(1, n_laps + 1):
                for age in range(1, lap + 1):
                    rows.append(_lap_row(ctx, lap, s + 1, compound, age))
                    index.append((s, c, lap, age))
    preds = predict_laps(rows)

    per_lap = np.full((max_stints, len(compounds), n_laps + 2, n_laps + 1), np.nan)
    s_i, c_i, l_i, a_i = np.array(index).T
    per_lap[s_i, c_i, l_i, a_i] = preds

    cost = np.full((max_stints, len(compounds), n_laps + 2, n_laps + 1), np.inf)
    for s in range(max_stints):
        for c in range(len(compounds)):
            for start in range(1, n_laps + 1):
                n = np.arange(1, n_laps - start + 2)
                laps = per_lap[s, c, start + n - 1, n]
                cost[s, c, start, 1 : len(n) + 1] = np.cumsum(laps)
    return cost


def optimise(
    ctx: RaceContext,
    compounds: list[str] | None = None,
    max_stops: int = 2,
    min_stint_laps: int = 5,
    max_stint_laps: int | None = None,
    require_two_compounds: bool = True,
    top_n: int = 5,
) -> list[dict]:
    """Search every strategy with 1..max_stops stops and return the fastest.

    The search is exhaustive over pit laps and compound orders (2-stop on a
    60-lap race is ~40k strategies); it is fast because each stint's cost is
    looked up from a precomputed table.
    """
    compounds = [c.upper() for c in (compounds or list(DRY_COMPOUNDS))]
    bad = [c for c in compounds if c not in VALID_COMPOUNDS]
    if bad:
        raise ValueError(f"Unknown compounds: {bad}")
    if not 1 <= max_stops <= 3:
        raise ValueError("max_stops must be between 1 and 3.")
    n = ctx.total_laps
    max_stint_laps = max_stint_laps or n
    if min_stint_laps * 2 > n:
        raise ValueError("min_stint_laps is too large for this race distance.")

    cost = _stint_cost_table(ctx, compounds, max_stops + 1)
    candidates: list[tuple[float, tuple, tuple]] = []

    for stops in range(1, max_stops + 1):
        n_stints = stops + 1
        # Every pit-lap combination as rows of stint boundaries.
        pits = np.array(list(itertools.combinations(range(1, n), stops)), dtype=int)
        bounds = np.column_stack(
            [np.zeros(len(pits), dtype=int), pits, np.full(len(pits), n)]
        )
        lengths = np.diff(bounds, axis=1)
        ok = (lengths.min(axis=1) >= min_stint_laps) & (lengths.max(axis=1) <= max_stint_laps)
        bounds, lengths = bounds[ok], lengths[ok]
        if not len(lengths):
            continue
        for order in itertools.product(range(len(compounds)), repeat=n_stints):
            names = tuple(compounds[i] for i in order)
            if require_two_compounds and len(set(names) & set(DRY_COMPOUNDS)) < 2:
                continue
            totals = stops * ctx.pit_loss_s + sum(
                cost[s, order[s], bounds[:, s] + 1, lengths[:, s]] for s in range(n_stints)
            )
            best = int(np.argmin(totals))
            # Only the best pit timing per compound sequence is ever reported.
            candidates.append((float(totals[best]), names, tuple(int(x) for x in lengths[best])))

    if not candidates:
        raise ValueError("No strategy satisfies the given constraints.")

    candidates.sort(key=lambda c: c[0])
    best_time = candidates[0][0]
    results, seen = [], set()
    for total, names, lengths in candidates:
        # Keep only the best pit timing for each compound sequence, so the
        # top-N shows genuinely different strategies.
        if names in seen:
            continue
        seen.add(names)
        results.append(
            {
                "name": f"{len(names) - 1}-stop " + "-".join(c[0] for c in names),
                "stops": len(names) - 1,
                "stints": [{"compound": c, "laps": l} for c, l in zip(names, lengths)],
                "pit_laps": list(itertools.accumulate(lengths))[:-1],
                "total_time_s": round(total, 3),
                "gap_to_best_s": round(total - best_time, 3),
            }
        )
        if len(results) >= top_n:
            break
    return results


def degradation_curves(ctx: RaceContext, compounds: list[str], max_age: int, start_lap: int) -> dict:
    """Predicted lap time vs tyre age for each compound, from start_lap,
    with fuel burning off as the stint goes on."""
    out = {}
    for compound in compounds:
        laps = range(start_lap, min(start_lap + max_age, ctx.total_laps + 1))
        rows = [_lap_row(ctx, lap, 1, compound.upper(), lap - start_lap + 1) for lap in laps]
        preds = predict_laps(rows)
        out[compound.upper()] = [
            {"tyre_age": i + 1, "lap": lap, "lap_time_s": round(float(t), 3)}
            for i, (lap, t) in enumerate(zip(laps, preds))
        ]
    return out


def main():
    ctx = RaceContext(year=2023, race_name="Bahrain Grand Prix", driver_code="VER", total_laps=57)
    for name, stints in {
        "one_stop M-H": [{"compound": "MEDIUM", "laps": 27}, {"compound": "HARD", "laps": 30}],
        "two_stop S-M-H": [
            {"compound": "SOFT", "laps": 15},
            {"compound": "MEDIUM", "laps": 20},
            {"compound": "HARD", "laps": 22},
        ],
    }.items():
        r = simulate(ctx, stints)
        print(f"{name:15s} {r.total_time_s:8.2f} s  pits {r.pit_laps}")

    print("\nOptimiser top 5:")
    for r in optimise(ctx):
        print(f"  {r['name']:14s} {r['total_time_s']:9.2f} s  +{r['gap_to_best_s']:.2f}  pits {r['pit_laps']}")


if __name__ == "__main__":
    main()
