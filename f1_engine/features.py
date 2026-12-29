"""Shared leak-free pre-race feature engineering and explainability for F1 models.

This module is pure pandas/numpy/scikit-learn (zero Streamlit imports) and is
shared by both ``train.py`` and runtime inference so there is zero train–serve skew.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_engine.config import (
    DATASETS_DIR,
    FEATURE_NAMES,
    MODEL_FEATURES,
    MODERN_ERA_START_YEAR,
)
from f1_engine.data import get_finished_status_ids

# =========================================
# DEFAULT FALLBACKS & NEUTRAL BASELINES
# =========================================

DEFAULT_DRIVER_FORM: float = 50.0
DEFAULT_DRIVER_PODIUM_RATE: float = 0.10
DEFAULT_CONSTRUCTOR_POINTS: float = 4.0
DEFAULT_CONSTRUCTOR_RELIABILITY_RISK: float = 15.0
DEFAULT_TEAM_MEDIAN_PIT_MS: float = 24000.0
DEFAULT_CONSTRUCTOR_CIRCUIT_PODIUM_RATE: float = 0.14
DEFAULT_DRIVER_CHAMPIONSHIP_POS: float = 10.0
DEFAULT_CONSTRUCTOR_CHAMPIONSHIP_POS: float = 5.0

PIT_MS_MIN: float = 18000.0
PIT_MS_MAX: float = 45000.0
QUAL_GAP_MIN: float = 0.0
QUAL_GAP_MAX: float = 10.0

DEFAULT_EXPLAIN_BASELINES: dict[str, float] = {
    "grid": 10.0,
    "qualifying_gap_pct": 1.2,
    "driver_rolling_form": DEFAULT_DRIVER_FORM,
    "driver_rolling_podium_rate": DEFAULT_DRIVER_PODIUM_RATE,
    "constructor_rolling_points": DEFAULT_CONSTRUCTOR_POINTS,
    "constructor_reliability_risk": DEFAULT_CONSTRUCTOR_RELIABILITY_RISK,
    "team_median_pit_ms": DEFAULT_TEAM_MEDIAN_PIT_MS,
    "driver_circuit_podium_rate": DEFAULT_DRIVER_PODIUM_RATE,
    "constructor_circuit_podium_rate": DEFAULT_CONSTRUCTOR_CIRCUIT_PODIUM_RATE,
    "driver_championship_pos": DEFAULT_DRIVER_CHAMPIONSHIP_POS,
    "constructor_championship_pos": DEFAULT_CONSTRUCTOR_CHAMPIONSHIP_POS,
}


# =========================================
# PARSING HELPERS
# =========================================


def parse_lap_time_ms(time_str: Any) -> float | None:
    """Parse an Ergast lap-time string (e.g. ``'1:23.456'`` or ``'83.456'``) to ms.

    Safely returns ``None`` for ``None``, ``NaN``, ``'\\N'``, empty strings, or
    unparseable/non-positive values.
    """
    if time_str is None:
        return None
    if isinstance(time_str, (int, float, np.number)):
        val = float(time_str)
        return val if (np.isfinite(val) and val > 0.0) else None

    text = str(time_str).strip()
    if not text or text in {"\\N", "nan", "NaN", "None", "N/A"}:
        return None

    parts = text.split(":")
    try:
        if len(parts) == 1:
            total_ms = float(parts[0]) * 1000.0
        elif len(parts) == 2:
            minutes = int(parts[0])
            seconds = float(parts[1])
            total_ms = (minutes * 60.0 + seconds) * 1000.0
        elif len(parts) == 3:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            total_ms = (hours * 3600.0 + minutes * 60.0 + seconds) * 1000.0
        else:
            return None
    except ValueError:
        return None

    return total_ms if (np.isfinite(total_ms) and total_ms > 0.0) else None


def _compute_qualifying_gaps(qualifying: pd.DataFrame) -> pd.DataFrame:
    """Return ``(raceId, driverId, qualifying_gap_pct)`` from ``qualifying.csv``."""
    qual = qualifying[["raceId", "driverId", "q1", "q2", "q3"]].copy()
    for col in ("q1", "q2", "q3"):
        qual[f"{col}_ms"] = qual[col].map(parse_lap_time_ms)

    qual["best_qual_ms"] = qual[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
    qual = qual.dropna(subset=["best_qual_ms"]).copy()
    if qual.empty:
        return pd.DataFrame(columns=["raceId", "driverId", "qualifying_gap_pct"])

    # In case of duplicate rows per (raceId, driverId), keep fastest lap
    qual = (
        qual.groupby(["raceId", "driverId"], as_index=False)["best_qual_ms"]
        .min()
    )
    pole_ms = qual.groupby("raceId")["best_qual_ms"].transform("min")
    qual["qualifying_gap_pct"] = (
        ((qual["best_qual_ms"] - pole_ms) / pole_ms) * 100.0
    ).clip(QUAL_GAP_MIN, QUAL_GAP_MAX)

    return qual[["raceId", "driverId", "qualifying_gap_pct"]]


def _compute_prior_constructor_rolling(
    df: pd.DataFrame,
    value_col: str,
    window: int,
    fallback: float,
    scale: float = 1.0,
) -> pd.Series:
    """Compute strictly prior-race rolling mean over the last ``window`` entries.

    Sorting by ``(constructorId, year, round, driverId)`` and taking the rolling
    statistic at the end of each ``(constructorId, year, round)`` before shifting
    by one race guarantees zero same-race teammate leakage.
    """
    ordered = df[["constructorId", "year", "round", "driverId", value_col]].sort_values(
        ["constructorId", "year", "round", "driverId"]
    )
    ordered["_roll"] = (
        ordered.groupby("constructorId")[value_col]
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
    )
    race_end = (
        ordered.groupby(["constructorId", "year", "round"], as_index=False)["_roll"]
        .last()
        .sort_values(["constructorId", "year", "round"])
    )
    race_end["_prior"] = (
        race_end.groupby("constructorId")["_roll"].shift(1) * scale
    ).fillna(fallback)

    merged = df[["constructorId", "year", "round"]].merge(
        race_end[["constructorId", "year", "round", "_prior"]],
        on=["constructorId", "year", "round"],
        how="left",
    )
    return merged["_prior"].fillna(fallback).to_numpy(dtype=float)


def _compute_prior_team_pit_ms(
    df: pd.DataFrame,
    pit_stops: pd.DataFrame,
) -> np.ndarray:
    """Compute strictly prior rolling median pit-stop duration (ms) per constructor."""
    race_keys = df[["constructorId", "year", "round"]].drop_duplicates().sort_values(
        ["constructorId", "year", "round"]
    )

    if pit_stops.empty:
        return np.full(len(df), DEFAULT_TEAM_MEDIAN_PIT_MS, dtype=float)

    ps = pit_stops[["raceId", "driverId", "milliseconds"]].copy()
    ps["milliseconds"] = pd.to_numeric(ps["milliseconds"], errors="coerce")
    ps = ps.dropna(subset=["milliseconds"])
    ps = ps[ps["milliseconds"] > 0.0]

    ps = ps.merge(
        df[["raceId", "driverId", "constructorId", "year", "round"]].drop_duplicates(),
        on=["raceId", "driverId"],
        how="inner",
    )
    if ps.empty:
        return np.full(len(df), DEFAULT_TEAM_MEDIAN_PIT_MS, dtype=float)

    race_pit_med = (
        ps.groupby(["constructorId", "year", "round"], as_index=False)["milliseconds"]
        .median()
        .rename(columns={"milliseconds": "race_pit_ms"})
    )
    race_pit_med["race_pit_ms"] = race_pit_med["race_pit_ms"].clip(PIT_MS_MIN, PIT_MS_MAX)

    team_timeline = race_keys.merge(
        race_pit_med,
        on=["constructorId", "year", "round"],
        how="left",
    ).sort_values(["constructorId", "year", "round"])

    team_timeline["team_median_pit_ms"] = (
        team_timeline.groupby("constructorId")["race_pit_ms"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).median())
        .groupby(team_timeline["constructorId"])
        .ffill()
        .fillna(DEFAULT_TEAM_MEDIAN_PIT_MS)
        .clip(PIT_MS_MIN, PIT_MS_MAX)
    )

    merged = df[["constructorId", "year", "round"]].merge(
        team_timeline[["constructorId", "year", "round", "team_median_pit_ms"]],
        on=["constructorId", "year", "round"],
        how="left",
    )
    return merged["team_median_pit_ms"].fillna(DEFAULT_TEAM_MEDIAN_PIT_MS).to_numpy(dtype=float)


def _compute_prior_constructor_circuit_rate(df: pd.DataFrame) -> np.ndarray:
    """Compute strictly prior expanding podium rate for ``(constructorId, circuitId)``."""
    race_agg = (
        df.groupby(["constructorId", "circuitId", "year", "round"], as_index=False)["Podium"]
        .agg(podium_sum="sum", entry_count="count")
        .sort_values(["constructorId", "circuitId", "year", "round"])
    )
    grp = race_agg.groupby(["constructorId", "circuitId"])
    prior_podiums = grp["podium_sum"].cumsum().shift(1)
    prior_entries = grp["entry_count"].cumsum().shift(1)

    # Mask boundaries where group changed
    same_group = (
        (race_agg["constructorId"] == race_agg["constructorId"].shift(1))
        & (race_agg["circuitId"] == race_agg["circuitId"].shift(1))
    )
    race_agg["constructor_circuit_podium_rate"] = np.where(
        same_group & (prior_entries > 0),
        prior_podiums / prior_entries,
        DEFAULT_CONSTRUCTOR_CIRCUIT_PODIUM_RATE,
    )

    merged = df[["constructorId", "circuitId", "year", "round"]].merge(
        race_agg[
            ["constructorId", "circuitId", "year", "round", "constructor_circuit_podium_rate"]
        ],
        on=["constructorId", "circuitId", "year", "round"],
        how="left",
    )
    return (
        merged["constructor_circuit_podium_rate"]
        .fillna(DEFAULT_CONSTRUCTOR_CIRCUIT_PODIUM_RATE)
        .to_numpy(dtype=float)
    )


def _merge_prior_season_standing(
    df: pd.DataFrame,
    standings: pd.DataFrame,
    races: pd.DataFrame,
    entity_col: str,
    out_col: str,
    fallback: float,
) -> np.ndarray:
    """Attach each entity's championship position from the previous round of the same season."""
    st = standings[["raceId", entity_col, "position"]].merge(
        races[["raceId", "year", "round"]],
        on="raceId",
        how="inner",
    )
    st["position"] = pd.to_numeric(st["position"], errors="coerce")
    st["year"] = pd.to_numeric(st["year"], errors="coerce")
    st["round"] = pd.to_numeric(st["round"], errors="coerce")
    st = st.dropna(subset=[entity_col, "year", "round", "position"]).copy()
    if st.empty:
        return np.full(len(df), fallback, dtype=float)

    st[entity_col] = st[entity_col].astype(int)
    st["year"] = st["year"].astype(int)
    st["round"] = st["round"].astype(int)
    st = (
        st.sort_values(["round", "year", entity_col])
        .drop_duplicates(subset=["year", entity_col, "round"], keep="last")
        .rename(columns={"position": out_col})
    )

    left = df[[entity_col, "year", "round"]].copy()
    left["_orig_idx"] = np.arange(len(left))
    left[entity_col] = left[entity_col].astype(int)
    left["year"] = left["year"].astype(int)
    left["round"] = left["round"].astype(int)
    left = left.sort_values(["round", "year", entity_col])

    merged = pd.merge_asof(
        left,
        st[["year", entity_col, "round", out_col]],
        on="round",
        by=["year", entity_col],
        direction="backward",
        allow_exact_matches=False,
    )
    merged = merged.sort_values("_orig_idx")
    return merged[out_col].fillna(fallback).to_numpy(dtype=float)


# =========================================
# TRAINING FEATURE FRAME
# =========================================


def build_prerace_feature_frame(
    datasets_dir: Path = DATASETS_DIR,
    start_year: int = MODERN_ERA_START_YEAR,
) -> pd.DataFrame:
    """Build the strictly leak-free modern-era pre-race feature DataFrame.

    Loads ``results.csv``, ``races.csv``, ``status.csv``, ``qualifying.csv``,
    ``pit_stops.csv``, ``driver_standings.csv``, and ``constructor_standings.csv``
    from ``datasets_dir`` and computes all 11 ``MODEL_FEATURES`` with zero
    future or same-race teammate leakage.

    Returns:
        DataFrame containing metadata columns (``year``, ``round``, ``raceId``,
        ``driverId``, ``constructorId``, ``circuitId``), all 11 ``MODEL_FEATURES``,
        and targets (``Podium``, ``positionOrder``).
    """
    base_dir = Path(datasets_dir)
    results = pd.read_csv(base_dir / "results.csv")
    races = pd.read_csv(base_dir / "races.csv")
    status = pd.read_csv(base_dir / "status.csv")
    qualifying = pd.read_csv(base_dir / "qualifying.csv")
    pit_stops = pd.read_csv(base_dir / "pit_stops.csv")
    driver_standings = pd.read_csv(base_dir / "driver_standings.csv")
    constructor_standings = pd.read_csv(base_dir / "constructor_standings.csv")

    races_modern = races[pd.to_numeric(races["year"], errors="coerce") >= start_year].copy()
    df = results.merge(
        races_modern[["raceId", "year", "round", "circuitId"]],
        on="raceId",
        how="inner",
    )

    numeric_cols = (
        "raceId",
        "driverId",
        "constructorId",
        "circuitId",
        "grid",
        "positionOrder",
        "points",
        "statusId",
        "year",
        "round",
    )
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "raceId",
            "driverId",
            "constructorId",
            "circuitId",
            "grid",
            "positionOrder",
            "statusId",
            "year",
            "round",
        ]
    ).copy()

    for col in ("raceId", "driverId", "constructorId", "circuitId", "statusId", "year", "round"):
        df[col] = df[col].astype(int)
    df["points"] = df["points"].fillna(0.0)

    # 1) Starting grid: remap pit-lane starts (0) to 20 and clip to [1, 20]
    df["grid"] = df["grid"].replace(0, 20).clip(1, 20).astype(float)

    # Targets & intermediate per-race outcomes (never used unshifted as features)
    df["Podium"] = (df["positionOrder"] <= 3).astype(int)
    df["_finish_score"] = np.maximum(0.0, 21.0 - df["positionOrder"].astype(float)) * 5.0
    finished_ids = get_finished_status_ids(status)
    df["_dnf_flag"] = (~df["statusId"].isin(finished_ids)).astype(float)

    # 2) Qualifying gap to pole (%) from qualifying.csv
    qual_gaps = _compute_qualifying_gaps(qualifying)
    df = df.merge(qual_gaps, on=["raceId", "driverId"], how="left")
    grid_medians = df.groupby("grid")["qualifying_gap_pct"].median().to_dict()
    fallback_gap = df["grid"].map(
        lambda g: grid_medians.get(g, min(QUAL_GAP_MAX, max(0.0, (float(g) - 1.0) * 0.15)))
    )
    df["qualifying_gap_pct"] = (
        df["qualifying_gap_pct"].fillna(fallback_gap).clip(QUAL_GAP_MIN, QUAL_GAP_MAX)
    )

    # 3–4) Driver rolling form (5-race) and podium rate (10-race), strictly prior
    df = df.sort_values(["driverId", "year", "round"]).reset_index(drop=True)
    df["driver_rolling_form"] = (
        df.groupby("driverId")["_finish_score"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(DEFAULT_DRIVER_FORM)
    )
    df["driver_rolling_podium_rate"] = (
        df.groupby("driverId")["Podium"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
        .fillna(DEFAULT_DRIVER_PODIUM_RATE)
    )

    # 5–6) Constructor rolling points & reliability risk (strictly prior-race 10-entry)
    df["constructor_rolling_points"] = _compute_prior_constructor_rolling(
        df,
        value_col="points",
        window=10,
        fallback=DEFAULT_CONSTRUCTOR_POINTS,
        scale=1.0,
    )
    df["constructor_reliability_risk"] = _compute_prior_constructor_rolling(
        df,
        value_col="_dnf_flag",
        window=10,
        fallback=DEFAULT_CONSTRUCTOR_RELIABILITY_RISK,
        scale=100.0,
    )

    # 7) Team median pit-stop duration (ms), strictly prior
    df["team_median_pit_ms"] = _compute_prior_team_pit_ms(df, pit_stops)

    # 8) Driver circuit expanding podium rate, strictly prior
    df = df.sort_values(["driverId", "circuitId", "year", "round"]).reset_index(drop=True)
    driver_circuit_raw = df.groupby(["driverId", "circuitId"])["Podium"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    df["driver_circuit_podium_rate"] = (
        driver_circuit_raw.fillna(df["driver_rolling_podium_rate"]).fillna(
            DEFAULT_DRIVER_PODIUM_RATE
        )
    )

    # 9) Constructor circuit expanding podium rate, strictly prior-race
    df["constructor_circuit_podium_rate"] = _compute_prior_constructor_circuit_rate(df)

    # 10–11) Championship standings entering the race (previous round of same season)
    df["driver_championship_pos"] = _merge_prior_season_standing(
        df=df,
        standings=driver_standings,
        races=races_modern,
        entity_col="driverId",
        out_col="driver_championship_pos",
        fallback=DEFAULT_DRIVER_CHAMPIONSHIP_POS,
    )
    df["constructor_championship_pos"] = _merge_prior_season_standing(
        df=df,
        standings=constructor_standings,
        races=races_modern,
        entity_col="constructorId",
        out_col="constructor_championship_pos",
        fallback=DEFAULT_CONSTRUCTOR_CHAMPIONSHIP_POS,
    )

    output_cols = [
        "year",
        "round",
        "raceId",
        "driverId",
        "constructorId",
        "circuitId",
        *MODEL_FEATURES,
        "Podium",
        "positionOrder",
    ]
    out = df[output_cols].copy()
    for col in MODEL_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = (
        out.dropna(subset=[*MODEL_FEATURES, "Podium", "positionOrder"])
        .sort_values(["year", "round", "grid"])
        .reset_index(drop=True)
    )
    out["Podium"] = out["Podium"].astype(int)
    out["positionOrder"] = out["positionOrder"].astype(float)
    return out


# =========================================
# INFERENCE FEATURE STORE
# =========================================


@dataclass(frozen=True)
class PreRaceFeatureStore:
    """Fast O(1) lookup store of latest pre-race historical stats for inference."""

    driver_stats: dict[int, dict[str, float]]
    constructor_stats: dict[int, dict[str, float]]
    driver_circuit_podium_rate: dict[tuple[int, int], float]
    constructor_circuit_podium_rate: dict[tuple[int, int], float]
    grid_median_qual_gap: dict[int, float]


def build_feature_store(
    datasets_dir: Path = DATASETS_DIR,
    start_year: int = MODERN_ERA_START_YEAR,
) -> PreRaceFeatureStore:
    """Pre-compute latest historical statistics for zero-skew runtime inference."""
    base_dir = Path(datasets_dir)
    results = pd.read_csv(base_dir / "results.csv")
    races = pd.read_csv(base_dir / "races.csv")
    status = pd.read_csv(base_dir / "status.csv")
    qualifying = pd.read_csv(base_dir / "qualifying.csv")
    pit_stops = pd.read_csv(base_dir / "pit_stops.csv")
    driver_standings = pd.read_csv(base_dir / "driver_standings.csv")
    constructor_standings = pd.read_csv(base_dir / "constructor_standings.csv")

    races_modern = races[pd.to_numeric(races["year"], errors="coerce") >= start_year].copy()
    df = results.merge(
        races_modern[["raceId", "year", "round", "circuitId"]],
        on="raceId",
        how="inner",
    )

    for col in (
        "raceId",
        "driverId",
        "constructorId",
        "circuitId",
        "grid",
        "positionOrder",
        "points",
        "statusId",
        "year",
        "round",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "raceId",
            "driverId",
            "constructorId",
            "circuitId",
            "grid",
            "positionOrder",
            "statusId",
            "year",
            "round",
        ]
    ).copy()
    for col in ("raceId", "driverId", "constructorId", "circuitId", "statusId", "year", "round"):
        df[col] = df[col].astype(int)
    df["points"] = df["points"].fillna(0.0)
    df["grid"] = df["grid"].replace(0, 20).clip(1, 20).astype(int)
    df["Podium"] = (df["positionOrder"] <= 3).astype(int)
    df["finish_score"] = np.maximum(0.0, 21.0 - df["positionOrder"].astype(float)) * 5.0
    finished_ids = get_finished_status_ids(status)
    df["dnf_flag"] = (~df["statusId"].isin(finished_ids)).astype(float)

    qual_gaps = _compute_qualifying_gaps(qualifying)
    df = df.merge(qual_gaps, on=["raceId", "driverId"], how="left")

    # Grid-slot median qualifying gap
    grid_med_series = df.groupby("grid")["qualifying_gap_pct"].median().dropna()
    grid_median_qual_gap: dict[int, float] = {}
    for g in range(1, 21):
        if g in grid_med_series.index:
            grid_median_qual_gap[g] = float(
                np.clip(grid_med_series.loc[g], QUAL_GAP_MIN, QUAL_GAP_MAX)
            )
        else:
            grid_median_qual_gap[g] = float(np.clip((g - 1) * 0.15, QUAL_GAP_MIN, QUAL_GAP_MAX))

    # Latest driver standings per driverId
    ds = driver_standings[["raceId", "driverId", "position"]].merge(
        races_modern[["raceId", "year", "round"]],
        on="raceId",
        how="inner",
    )
    ds["position"] = pd.to_numeric(ds["position"], errors="coerce")
    ds = ds.dropna(subset=["driverId", "year", "round", "position"]).sort_values(
        ["year", "round"]
    )
    latest_driver_pos: dict[int, float] = {
        int(k): float(v)
        for k, v in ds.groupby("driverId")["position"].last().items()
    }

    # Latest constructor standings per constructorId
    cs = constructor_standings[["raceId", "constructorId", "position"]].merge(
        races_modern[["raceId", "year", "round"]],
        on="raceId",
        how="inner",
    )
    cs["position"] = pd.to_numeric(cs["position"], errors="coerce")
    cs = cs.dropna(subset=["constructorId", "year", "round", "position"]).sort_values(
        ["year", "round"]
    )
    latest_constructor_pos: dict[int, float] = {
        int(k): float(v)
        for k, v in cs.groupby("constructorId")["position"].last().items()
    }

    # Latest driver stats (including most recent completed race)
    df_driver = df.sort_values(["driverId", "year", "round"])
    driver_stats: dict[int, dict[str, float]] = {}
    for driver_id, grp in df_driver.groupby("driverId"):
        d_id = int(driver_id)
        recent_5 = grp.tail(5)
        recent_10 = grp.tail(10)
        q_vals = recent_10["qualifying_gap_pct"].dropna()
        avg_q_gap = float(q_vals.mean()) if not q_vals.empty else 1.2
        driver_stats[d_id] = {
            "driver_rolling_form": float(recent_5["finish_score"].mean()),
            "driver_rolling_podium_rate": float(recent_10["Podium"].mean()),
            "driver_championship_pos": latest_driver_pos.get(d_id, DEFAULT_DRIVER_CHAMPIONSHIP_POS),
            "avg_qualifying_gap_pct": float(np.clip(avg_q_gap, QUAL_GAP_MIN, QUAL_GAP_MAX)),
        }

    # Latest team median pit stop duration (ms)
    ps = pit_stops[["raceId", "driverId", "milliseconds"]].copy()
    ps["milliseconds"] = pd.to_numeric(ps["milliseconds"], errors="coerce")
    ps = ps.dropna(subset=["milliseconds"])
    ps = ps[ps["milliseconds"] > 0.0].merge(
        df[["raceId", "driverId", "constructorId", "year", "round"]].drop_duplicates(),
        on=["raceId", "driverId"],
        how="inner",
    )
    latest_team_pit: dict[int, float] = {}
    if not ps.empty:
        race_pit = (
            ps.groupby(["constructorId", "year", "round"], as_index=False)["milliseconds"]
            .median()
            .sort_values(["constructorId", "year", "round"])
        )
        race_pit["milliseconds"] = race_pit["milliseconds"].clip(PIT_MS_MIN, PIT_MS_MAX)
        for cid, grp in race_pit.groupby("constructorId"):
            latest_team_pit[int(cid)] = float(
                np.clip(grp.tail(10)["milliseconds"].median(), PIT_MS_MIN, PIT_MS_MAX)
            )

    # Latest constructor stats (including most recent completed race)
    df_ctor = df.sort_values(["constructorId", "year", "round", "driverId"])
    constructor_stats: dict[int, dict[str, float]] = {}
    for constructor_id, grp in df_ctor.groupby("constructorId"):
        c_id = int(constructor_id)
        recent_10 = grp.tail(10)
        constructor_stats[c_id] = {
            "constructor_rolling_points": float(recent_10["points"].mean()),
            "constructor_reliability_risk": float(recent_10["dnf_flag"].mean() * 100.0),
            "team_median_pit_ms": latest_team_pit.get(c_id, DEFAULT_TEAM_MEDIAN_PIT_MS),
            "constructor_championship_pos": latest_constructor_pos.get(
                c_id, DEFAULT_CONSTRUCTOR_CHAMPIONSHIP_POS
            ),
        }

    # Circuit-specific podium rates
    driver_circuit_podium_rate: dict[tuple[int, int], float] = {
        (int(d_id), int(c_id)): float(rate)
        for (d_id, c_id), rate in df.groupby(["driverId", "circuitId"])["Podium"].mean().items()
    }
    constructor_circuit_podium_rate: dict[tuple[int, int], float] = {
        (int(ctor_id), int(c_id)): float(rate)
        for (ctor_id, c_id), rate in (
            df.groupby(["constructorId", "circuitId"])["Podium"].mean().items()
        )
    }

    return PreRaceFeatureStore(
        driver_stats=driver_stats,
        constructor_stats=constructor_stats,
        driver_circuit_podium_rate=driver_circuit_podium_rate,
        constructor_circuit_podium_rate=constructor_circuit_podium_rate,
        grid_median_qual_gap=grid_median_qual_gap,
    )


def build_inference_features(
    store: PreRaceFeatureStore,
    driver_id: int,
    constructor_id: int,
    circuit_id: int,
    grid: int,
    recent_form_override: float | None = None,
    reliability_risk_override: float | None = None,
    pit_crew_rating: float | None = None,
) -> dict[str, float]:
    """Build an exact 11-feature dict matching ``MODEL_FEATURES`` for inference.

    Uses real pre-race historical statistics from ``store`` by default so
    post-ML strategy sliders do not double-count. Optional overrides allow
    targeted sensitivity experiments when explicitly requested.
    """
    d_id = int(driver_id)
    c_id = int(constructor_id)
    circ_id = int(circuit_id)
    grid_val = 20 if int(grid) == 0 else int(np.clip(int(grid), 1, 20))

    d_stats = store.driver_stats.get(
        d_id,
        {
            "driver_rolling_form": DEFAULT_DRIVER_FORM,
            "driver_rolling_podium_rate": DEFAULT_DRIVER_PODIUM_RATE,
            "driver_championship_pos": DEFAULT_DRIVER_CHAMPIONSHIP_POS,
            "avg_qualifying_gap_pct": 1.2,
        },
    )
    c_stats = store.constructor_stats.get(
        c_id,
        {
            "constructor_rolling_points": DEFAULT_CONSTRUCTOR_POINTS,
            "constructor_reliability_risk": DEFAULT_CONSTRUCTOR_RELIABILITY_RISK,
            "team_median_pit_ms": DEFAULT_TEAM_MEDIAN_PIT_MS,
            "constructor_championship_pos": DEFAULT_CONSTRUCTOR_CHAMPIONSHIP_POS,
        },
    )

    qual_gap = store.grid_median_qual_gap.get(
        grid_val,
        float(np.clip((grid_val - 1) * 0.15, QUAL_GAP_MIN, QUAL_GAP_MAX)),
    )

    driver_form = (
        float(np.clip(recent_form_override, 0.0, 100.0))
        if recent_form_override is not None
        else float(d_stats["driver_rolling_form"])
    )
    driver_podium_rate = float(d_stats["driver_rolling_podium_rate"])
    constructor_points = float(c_stats["constructor_rolling_points"])
    constructor_rel_risk = (
        float(np.clip(reliability_risk_override, 0.0, 100.0))
        if reliability_risk_override is not None
        else float(c_stats["constructor_reliability_risk"])
    )

    base_pit_ms = float(c_stats["team_median_pit_ms"])
    if pit_crew_rating is not None:
        # Map 1..10 rating around neutral 5 -> faster pit stop for higher rating
        team_pit_ms = float(
            np.clip(base_pit_ms - (float(pit_crew_rating) - 5.0) * 500.0, PIT_MS_MIN, PIT_MS_MAX)
        )
    else:
        team_pit_ms = base_pit_ms

    driver_circ_rate = store.driver_circuit_podium_rate.get(
        (d_id, circ_id), driver_podium_rate
    )
    ctor_circ_rate = store.constructor_circuit_podium_rate.get(
        (c_id, circ_id), DEFAULT_CONSTRUCTOR_CIRCUIT_PODIUM_RATE
    )

    features: dict[str, float] = {
        "grid": float(grid_val),
        "qualifying_gap_pct": float(qual_gap),
        "driver_rolling_form": driver_form,
        "driver_rolling_podium_rate": driver_podium_rate,
        "constructor_rolling_points": constructor_points,
        "constructor_reliability_risk": constructor_rel_risk,
        "team_median_pit_ms": team_pit_ms,
        "driver_circuit_podium_rate": float(driver_circ_rate),
        "constructor_circuit_podium_rate": float(ctor_circ_rate),
        "driver_championship_pos": float(d_stats["driver_championship_pos"]),
        "constructor_championship_pos": float(c_stats["constructor_championship_pos"]),
    }
    return {col: features[col] for col in MODEL_FEATURES}


# =========================================
# PER-PREDICTION EXPLAINABILITY
# =========================================


def _extract_linear_contributions(
    estimator: Any,
    X: pd.DataFrame,
) -> np.ndarray | None:
    """Compute exact ``z_i * coef_i`` log-odds contributions for linear pipelines."""
    # Direct Pipeline(scaler, clf)
    if hasattr(estimator, "named_steps"):
        steps = estimator.named_steps
        scaler = steps.get("scaler")
        clf = steps.get("clf")
        if scaler is not None and clf is not None and hasattr(clf, "coef_"):
            z = np.asarray(scaler.transform(X), dtype=float)[0]
            coef = np.asarray(clf.coef_, dtype=float).ravel()
            if len(z) == len(coef):
                return z * coef

    # CalibratedClassifierCV wrapping linear Pipelines
    if hasattr(estimator, "calibrated_classifiers_"):
        fold_contribs: list[np.ndarray] = []
        for cal_clf in estimator.calibrated_classifiers_:
            inner = getattr(cal_clf, "estimator", None)
            if inner is None:
                continue
            contrib = _extract_linear_contributions(inner, X)
            if contrib is not None:
                fold_contribs.append(contrib)
        if fold_contribs:
            return np.mean(fold_contribs, axis=0)

    return None


def explain_prediction(
    model: Any,
    feature_cols: Sequence[str],
    input_df: pd.DataFrame,
    baseline_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute per-prediction feature contributions for a single-row input.

    For linear ``Pipeline`` models (including ``CalibratedClassifierCV`` wrappers),
    returns exact standardized log-odds contributions ``z_i * coef_i``.
    For tree/ensemble models, returns finite-difference baseline-vs-input
    probability deltas ``P(input) - P(input with feature_i = baseline_i)``.

    Returns:
        DataFrame with columns ``["Feature", "Label", "Value", "Contribution", "Direction"]``
        sorted by ``abs(Contribution)`` descending.
    """
    cols = list(feature_cols)
    X = input_df[cols].iloc[[0]].copy()

    contribs = _extract_linear_contributions(model, X)
    if contribs is None:
        baselines = dict(DEFAULT_EXPLAIN_BASELINES)
        if baseline_values:
            baselines.update(baseline_values)

        base_prob = float(model.predict_proba(X)[0, 1])
        perturbed_rows: list[pd.Series] = []
        row_template = X.iloc[0]
        for col in cols:
            perturbed = row_template.copy()
            perturbed[col] = float(baselines.get(col, 0.0))
            perturbed_rows.append(perturbed)

        perturbed_df = pd.DataFrame(perturbed_rows, columns=cols)
        perturbed_probs = np.asarray(model.predict_proba(perturbed_df)[:, 1], dtype=float)
        contribs = base_prob - perturbed_probs

    rows: list[dict[str, Any]] = []
    for col, contrib in zip(cols, contribs, strict=True):
        c_val = float(contrib)
        if c_val > 1e-6:
            direction = "Positive"
        elif c_val < -1e-6:
            direction = "Negative"
        else:
            direction = "Neutral"
        rows.append(
            {
                "Feature": col,
                "Label": FEATURE_NAMES.get(col, col),
                "Value": float(X.iloc[0][col]),
                "Contribution": c_val,
                "Direction": direction,
            }
        )

    result = pd.DataFrame(rows)
    result = (
        result.reindex(result["Contribution"].abs().sort_values(ascending=False).index)
        .reset_index(drop=True)
    )
    return result
