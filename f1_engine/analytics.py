"""Pure pandas historical F1 analytics functions (Streamlit-free)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from f1_engine.config import RECENT_CONSTRUCTOR_RACES, RECENT_RACES, ROLLING_WINDOW
from f1_engine.data import F1DataBundle


def _longest_true_streak(values: pd.Series) -> int:
    """Count the longest consecutive run of truthy values in a Series."""
    max_streak = 0
    current = 0
    for val in values:
        if bool(val):
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return max_streak


def _current_true_streak(values: pd.Series) -> int:
    """Count the trailing consecutive run of truthy values in a Series."""
    streak = 0
    for val in reversed(values.tolist()):
        if bool(val):
            streak += 1
        else:
            break
    return streak


def head_to_head_comparison(
    bundle: F1DataBundle,
    driver1_id: int,
    driver2_id: int,
) -> dict[str, Any] | None:
    """Compare two drivers across all modern-era races they both entered."""
    d1_results = bundle.results[bundle.results["driverId"] == driver1_id].copy()
    d2_results = bundle.results[bundle.results["driverId"] == driver2_id].copy()

    common_races = set(d1_results["raceId"]) & set(d2_results["raceId"])
    races_together = len(common_races)
    if races_together == 0:
        return None

    d1_common = d1_results[d1_results["raceId"].isin(common_races)].copy()
    d2_common = d2_results[d2_results["raceId"].isin(common_races)].copy()

    d1_common["pos_int"] = pd.to_numeric(d1_common["positionOrder"], errors="coerce")
    d2_common["pos_int"] = pd.to_numeric(d2_common["positionOrder"], errors="coerce")

    d1_podiums = int((d1_common["pos_int"] <= 3).sum())
    d2_podiums = int((d2_common["pos_int"] <= 3).sum())
    d1_wins = int((d1_common["pos_int"] == 1).sum())
    d2_wins = int((d2_common["pos_int"] == 1).sum())
    d1_points = float(d1_common["points"].sum())
    d2_points = float(d2_common["points"].sum())

    d1_timeline = d1_common[["raceId", "pos_int", "points"]].rename(
        columns={"pos_int": "d1_pos", "points": "d1_points"}
    )
    d2_timeline = d2_common[["raceId", "pos_int", "points"]].rename(
        columns={"pos_int": "d2_pos", "points": "d2_points"}
    )

    timeline = (
        d1_timeline.merge(d2_timeline, on="raceId", how="inner")
        .merge(bundle.races[["raceId", "date", "name", "year"]], on="raceId", how="left")
        .sort_values(["date", "raceId"])
        .reset_index(drop=True)
    )
    timeline["d1_cum_points"] = timeline["d1_points"].cumsum()
    timeline["d2_cum_points"] = timeline["d2_points"].cumsum()
    timeline["d1_beat_d2"] = timeline["d1_pos"] < timeline["d2_pos"]

    d1_h2h_wins = int((timeline["d1_pos"] < timeline["d2_pos"]).sum())
    d2_h2h_wins = int((timeline["d2_pos"] < timeline["d1_pos"]).sum())

    return {
        "races_together": races_together,
        "d1_podiums": d1_podiums,
        "d2_podiums": d2_podiums,
        "d1_wins": d1_wins,
        "d2_wins": d2_wins,
        "d1_points": d1_points,
        "d2_points": d2_points,
        "d1_avg_finish": float(d1_common["pos_int"].mean()),
        "d2_avg_finish": float(d2_common["pos_int"].mean()),
        "d1_podium_rate": round(d1_podiums / races_together * 100.0, 2),
        "d2_podium_rate": round(d2_podiums / races_together * 100.0, 2),
        "d1_head_to_head_wins": d1_h2h_wins,
        "d2_head_to_head_wins": d2_h2h_wins,
        "timeline": timeline,
    }


def circuit_records_analysis(
    bundle: F1DataBundle,
    circuit_id: int,
) -> dict[str, Any] | None:
    """Compute historical winner, podium, grid, and DNF statistics for a circuit."""
    circuit_races = bundle.races[bundle.races["circuitId"] == circuit_id]["raceId"]
    circuit_results = bundle.results[bundle.results["raceId"].isin(circuit_races)].copy()
    if circuit_results.empty:
        return None

    circuit_results = circuit_results.merge(
        bundle.drivers[["driverId", "forename", "surname"]], on="driverId", how="left"
    ).merge(
        bundle.constructors[["constructorId", "name"]], on="constructorId", how="left"
    )
    circuit_results["driver_name"] = (
        circuit_results["forename"].astype(str) + " " + circuit_results["surname"].astype(str)
    )
    circuit_results["pos_int"] = pd.to_numeric(circuit_results["positionOrder"], errors="coerce")

    winners = circuit_results[circuit_results["pos_int"] == 1]
    podium = circuit_results[circuit_results["pos_int"] <= 3]

    top_winners = winners["driver_name"].value_counts().head(5)
    top_constructors = winners["name"].value_counts().head(5)
    top_podium_drivers = podium["driver_name"].value_counts().head(5)

    winner_grids = pd.to_numeric(winners["grid"], errors="coerce").dropna()
    avg_winner_grid = float(winner_grids.mean()) if not winner_grids.empty else float("nan")

    dnf_rate_pct = float((~circuit_results["statusId"].isin(bundle.finished_status_ids)).mean() * 100.0)

    return {
        "races_held": int(len(circuit_races)),
        "top_winners": top_winners,
        "top_constructors": top_constructors,
        "top_podium_drivers": top_podium_drivers,
        "avg_winner_grid": round(avg_winner_grid, 2) if pd.notna(avg_winner_grid) else None,
        "dnf_rate_pct": round(dnf_rate_pct, 2),
        "total_races_data": circuit_results,
    }


def driver_trend_analysis(
    bundle: F1DataBundle,
    driver_id: int,
) -> dict[str, Any] | None:
    """Analyze a driver's chronological form trend and circuit affinity.

    Merges canonical circuit names from ``bundle.circuits`` and reports podium
    rates consistently on a 0–100 percentage scale (``podium_rate_pct``).
    """
    driver_results = bundle.results[bundle.results["driverId"] == driver_id].copy()
    if driver_results.empty:
        return None

    driver_results = (
        driver_results.merge(
            bundle.races[["raceId", "date", "year", "round", "circuitId"]],
            on="raceId",
            how="left",
        )
        .sort_values(["date", "raceId"])
        .reset_index(drop=True)
    )

    driver_results["positionOrder_int"] = pd.to_numeric(
        driver_results["positionOrder"], errors="coerce"
    )
    driver_results["is_podium"] = driver_results["positionOrder_int"] <= 3

    driver_results["rolling_avg_finish"] = (
        driver_results["positionOrder_int"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    driver_results["rolling_podium_rate"] = (
        driver_results["is_podium"].rolling(ROLLING_WINDOW, min_periods=1).mean() * 100.0
    )
    driver_results["points_per_race"] = driver_results["points"]

    recent = driver_results.tail(RECENT_RACES).copy()

    circuit_performance = (
        driver_results.groupby("circuitId", as_index=False)
        .agg(
            avg_position=("positionOrder_int", "mean"),
            podium_rate_pct=("is_podium", lambda s: float(s.mean() * 100.0)),
            races_count=("raceId", "count"),
        )
        .merge(bundle.circuits[["circuitId", "name"]], on="circuitId", how="left")
    )
    circuit_performance["avg_position"] = circuit_performance["avg_position"].round(2)
    circuit_performance["podium_rate_pct"] = circuit_performance["podium_rate_pct"].round(2)

    best_circuits = circuit_performance.nsmallest(5, "avg_position").reset_index(drop=True)
    worst_circuits = circuit_performance.nlargest(5, "avg_position").reset_index(drop=True)
    overall_podium_rate_pct = round(float(driver_results["is_podium"].mean() * 100.0), 2)

    return {
        "all_results": driver_results,
        "recent_season": recent,
        "best_circuits": best_circuits,
        "worst_circuits": worst_circuits,
        "total_races": int(len(driver_results)),
        "podium_rate_pct": overall_podium_rate_pct,
    }


def constructor_analysis(
    bundle: F1DataBundle,
    constructor_id: int,
) -> dict[str, Any] | None:
    """Analyze constructor wins, podiums, reliability (DNF rate), and points trend."""
    const_results = bundle.results[bundle.results["constructorId"] == constructor_id].copy()
    if const_results.empty:
        return None

    const_results = (
        const_results.merge(bundle.races[["raceId", "date", "year"]], on="raceId", how="left")
        .sort_values(["date", "raceId"])
        .reset_index(drop=True)
    )
    const_results["positionOrder_int"] = pd.to_numeric(
        const_results["positionOrder"], errors="coerce"
    )

    wins = int((const_results["positionOrder_int"] == 1).sum())
    podiums = int((const_results["positionOrder_int"] <= 3).sum())
    total_races = int(len(const_results))
    dnfs = int((~const_results["statusId"].isin(bundle.finished_status_ids)).sum())

    const_results["rolling_avg_points"] = (
        const_results["points"].rolling(10, min_periods=1).mean()
    )
    recent = const_results.tail(RECENT_CONSTRUCTOR_RACES).copy()

    return {
        "wins": wins,
        "podiums": podiums,
        "total_races": total_races,
        "dnfs": dnfs,
        "podium_rate": round((podiums / total_races * 100.0) if total_races > 0 else 0.0, 2),
        "win_rate": round((wins / total_races * 100.0) if total_races > 0 else 0.0, 2),
        "dnf_rate": round((dnfs / total_races * 100.0) if total_races > 0 else 0.0, 2),
        "all_results": const_results,
        "recent_results": recent,
    }


def qualifying_impact_analysis(
    bundle: F1DataBundle,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze how qualifying position translates to race finishing position.

    Returns:
        ``(qual_impact, circuit_groups)`` where:
        - ``qual_impact`` is indexed by qualifying ``position`` with columns
          ``avg_finish_pos``, ``std_finish_pos``, ``avg_points``, ``races_count``.
        - ``circuit_groups`` has columns ``circuitId``, ``name``,
          ``avg_positions_gained`` (positive = drivers typically finish ahead of
          their qualifying slot), ``overtakes_per_race``, and ``entries``.
    """
    merged = bundle.qualifying.merge(
        bundle.results[["raceId", "driverId", "positionOrder", "points"]],
        on=["raceId", "driverId"],
        how="inner",
    ).merge(bundle.races[["raceId", "circuitId"]], on="raceId", how="left")

    merged["positionOrder"] = pd.to_numeric(merged["positionOrder"], errors="coerce")
    merged["position"] = pd.to_numeric(merged["position"], errors="coerce")
    merged = merged.dropna(subset=["position", "positionOrder"])

    qual_impact = (
        merged.groupby("position")
        .agg(
            avg_finish_pos=("positionOrder", "mean"),
            std_finish_pos=("positionOrder", "std"),
            avg_points=("points", "mean"),
            races_count=("driverId", "count"),
        )
        .round(2)
    )

    # Positive positions_gained means finishing ahead of qualifying position
    merged["positions_gained"] = merged["position"] - merged["positionOrder"]
    merged["overtakes"] = merged["positions_gained"].clip(lower=0)

    circuit_groups = (
        merged.groupby("circuitId", as_index=False)
        .agg(
            avg_positions_gained=("positions_gained", "mean"),
            overtakes_per_race=("overtakes", "mean"),
            entries=("driverId", "count"),
        )
        .merge(bundle.circuits[["circuitId", "name"]], on="circuitId", how="left")
    )
    circuit_groups["avg_positions_gained"] = circuit_groups["avg_positions_gained"].round(2)
    circuit_groups["overtakes_per_race"] = circuit_groups["overtakes_per_race"].round(2)

    return qual_impact, circuit_groups


def driver_streaks_analysis(
    bundle: F1DataBundle,
    driver_id: int,
) -> dict[str, int]:
    """Compute longest and current podium/win/DNF streaks for a driver."""
    driver_results = bundle.results[bundle.results["driverId"] == driver_id].copy()
    if driver_results.empty:
        return {
            "longest_podium_streak": 0,
            "longest_dnf_streak": 0,
            "longest_win_streak": 0,
            "current_podium_streak": 0,
            "recent_podiums_10": 0,
        }

    driver_results = (
        driver_results.merge(bundle.races[["raceId", "date"]], on="raceId", how="left")
        .sort_values(["date", "raceId"])
        .reset_index(drop=True)
    )

    pos = pd.to_numeric(driver_results["positionOrder"], errors="coerce")
    is_podium = pos <= 3
    is_win = pos == 1
    is_dnf = ~driver_results["statusId"].isin(bundle.finished_status_ids)

    return {
        "longest_podium_streak": _longest_true_streak(is_podium),
        "longest_dnf_streak": _longest_true_streak(is_dnf),
        "longest_win_streak": _longest_true_streak(is_win),
        "current_podium_streak": _current_true_streak(is_podium),
        "recent_podiums_10": int(is_podium.iloc[-10:].sum()),
    }


def constructor_dominance_analysis(
    bundle: F1DataBundle,
    constructor_id: int | None = None,
) -> dict[str, Any] | None:
    """Compute season-by-season constructor dominance metrics (points share, wins, 1-2s).

    Args:
        bundle: Loaded :class:`F1DataBundle`.
        constructor_id: Optional constructor ID to filter to a single team.
            When ``None``, returns dominance metrics across all modern-era constructors.

    Returns:
        Dictionary containing ``seasons`` (DataFrame), summary totals/rankings,
        and ``peak_season`` (dict or None), or ``None`` if no matching results exist.
    """
    all_with_year = bundle.results.merge(
        bundle.races[["raceId", "year"]], on="raceId", how="left"
    )
    if all_with_year.empty:
        return None

    all_with_year["pos_int"] = pd.to_numeric(all_with_year["positionOrder"], errors="coerce")
    year_total_points = all_with_year.groupby("year")["points"].sum().rename("year_total_points")

    if constructor_id is not None:
        scoped = all_with_year[all_with_year["constructorId"] == constructor_id].copy()
        if scoped.empty:
            return None
    else:
        scoped = all_with_year.copy()

    scoped["is_win"] = scoped["pos_int"] == 1
    scoped["is_p2"] = scoped["pos_int"] == 2
    scoped["is_podium"] = scoped["pos_int"] <= 3

    # Vectorized 1-2 finish detection per (year, constructorId, raceId)
    race_flags = (
        scoped.groupby(["year", "constructorId", "raceId"], as_index=False)
        .agg(has_p1=("is_win", "any"), has_p2=("is_p2", "any"))
    )
    race_flags["is_one_two"] = race_flags["has_p1"] & race_flags["has_p2"]
    one_two_by_season = (
        race_flags.groupby(["year", "constructorId"], as_index=False)["is_one_two"]
        .sum()
        .rename(columns={"is_one_two": "one_two_finishes"})
    )

    seasons_df = (
        scoped.groupby(["year", "constructorId"], as_index=False)
        .agg(
            points=("points", "sum"),
            wins=("is_win", "sum"),
            podiums=("is_podium", "sum"),
            races=("raceId", "nunique"),
        )
        .merge(one_two_by_season, on=["year", "constructorId"], how="left")
        .merge(year_total_points, on="year", how="left")
        .merge(
            bundle.constructors[["constructorId", "name"]].rename(
                columns={"name": "constructor_name"}
            ),
            on="constructorId",
            how="left",
        )
    )

    seasons_df["one_two_finishes"] = seasons_df["one_two_finishes"].fillna(0).astype(int)
    seasons_df["wins"] = seasons_df["wins"].astype(int)
    seasons_df["podiums"] = seasons_df["podiums"].astype(int)
    seasons_df["races"] = seasons_df["races"].astype(int)
    seasons_df["points_share"] = (
        (seasons_df["points"] / seasons_df["year_total_points"].replace(0, pd.NA)) * 100.0
    ).fillna(0.0).round(1)
    seasons_df["dominance_score"] = (
        (seasons_df["wins"] * 3 + seasons_df["podiums"] * 1 + seasons_df["one_two_finishes"] * 5)
        / seasons_df["races"].clip(lower=1)
    ).round(2)

    seasons_df = (
        seasons_df.drop(columns=["year_total_points"])
        .sort_values(["year", "dominance_score"], ascending=[True, False])
        .reset_index(drop=True)
    )

    peak_idx = seasons_df["dominance_score"].idxmax()
    peak_season = seasons_df.loc[peak_idx].to_dict() if not seasons_df.empty else None

    if constructor_id is not None:
        return {
            "seasons": seasons_df,
            "total_wins": int(seasons_df["wins"].sum()),
            "total_podiums": int(seasons_df["podiums"].sum()),
            "total_one_two": int(seasons_df["one_two_finishes"].sum()),
            "avg_dominance_score": round(float(seasons_df["dominance_score"].mean()), 2),
            "peak_season": peak_season,
        }

    constructor_summary = (
        seasons_df.groupby(["constructorId", "constructor_name"], as_index=False)
        .agg(
            total_wins=("wins", "sum"),
            total_podiums=("podiums", "sum"),
            total_one_two=("one_two_finishes", "sum"),
            total_points=("points", "sum"),
            avg_dominance_score=("dominance_score", "mean"),
            seasons_count=("year", "count"),
        )
        .sort_values("avg_dominance_score", ascending=False)
        .reset_index(drop=True)
    )
    constructor_summary["avg_dominance_score"] = constructor_summary["avg_dominance_score"].round(2)

    return {
        "seasons": seasons_df,
        "constructor_summary": constructor_summary,
        "peak_season": peak_season,
    }
