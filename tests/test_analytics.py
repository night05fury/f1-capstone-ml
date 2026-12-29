"""Unit tests for f1_engine.analytics historical analysis functions."""

from __future__ import annotations

import warnings

import pandas as pd

from f1_engine.analytics import (
    circuit_records_analysis,
    constructor_analysis,
    constructor_dominance_analysis,
    driver_streaks_analysis,
    driver_trend_analysis,
    head_to_head_comparison,
    qualifying_impact_analysis,
)
from f1_engine.data import F1DataBundle


def _find_driver_id(bundle: F1DataBundle, surname: str) -> int:
    for name, did in bundle.driver_name_to_id.items():
        if surname in name:
            return did
    raise AssertionError(f"Driver matching {surname!r} not found in modern drivers.")


def test_head_to_head_comparison(f1_bundle: F1DataBundle) -> None:
    ham_id = _find_driver_id(f1_bundle, "Hamilton")
    ver_id = _find_driver_id(f1_bundle, "Verstappen")

    h2h = head_to_head_comparison(f1_bundle, ham_id, ver_id)
    assert h2h is not None
    assert h2h["races_together"] > 50
    assert h2h["d1_wins"] <= h2h["d1_podiums"] <= h2h["races_together"]
    assert h2h["d2_wins"] <= h2h["d2_podiums"] <= h2h["races_together"]
    assert 0.0 <= h2h["d1_podium_rate"] <= 100.0
    assert 0.0 <= h2h["d2_podium_rate"] <= 100.0
    assert h2h["d1_head_to_head_wins"] + h2h["d2_head_to_head_wins"] <= h2h["races_together"]
    assert isinstance(h2h["timeline"], pd.DataFrame)
    assert len(h2h["timeline"]) == h2h["races_together"]

    assert head_to_head_comparison(f1_bundle, ham_id, -999999) is None


def test_circuit_records_analysis(f1_bundle: F1DataBundle) -> None:
    circuit_id = next(iter(f1_bundle.circuit_name_to_id.values()))
    records = circuit_records_analysis(f1_bundle, circuit_id)
    assert records is not None
    assert records["races_held"] > 0
    assert not records["top_winners"].empty
    assert not records["top_constructors"].empty
    assert not records["top_podium_drivers"].empty
    assert 0.0 <= records["dnf_rate_pct"] <= 100.0
    assert not records["total_races_data"].empty

    assert circuit_records_analysis(f1_bundle, -999999) is None


def test_driver_trend_analysis_no_duplicate_circuits_and_pct_bounds(
    f1_bundle: F1DataBundle,
) -> None:
    ham_id = _find_driver_id(f1_bundle, "Hamilton")
    trend = driver_trend_analysis(f1_bundle, ham_id)
    assert trend is not None
    assert trend["total_races"] > 0
    assert 0.0 <= trend["podium_rate_pct"] <= 100.0

    best = trend["best_circuits"]
    worst = trend["worst_circuits"]
    assert not best.empty
    assert not worst.empty
    assert best["name"].is_unique
    assert worst["name"].is_unique
    assert ((best["podium_rate_pct"] >= 0.0) & (best["podium_rate_pct"] <= 100.0)).all()
    assert ((worst["podium_rate_pct"] >= 0.0) & (worst["podium_rate_pct"] <= 100.0)).all()

    assert driver_trend_analysis(f1_bundle, -999999) is None


def test_constructor_analysis_and_driver_streaks_and_dominance(
    f1_bundle: F1DataBundle,
) -> None:
    merc_id = f1_bundle.constructor_name_to_id["Mercedes"]
    c_stats = constructor_analysis(f1_bundle, merc_id)
    assert c_stats is not None
    assert c_stats["total_races"] > 0
    assert c_stats["wins"] <= c_stats["podiums"] <= c_stats["total_races"]
    assert 0.0 <= c_stats["win_rate"] <= c_stats["podium_rate"] <= 100.0
    assert 0.0 <= c_stats["dnf_rate"] <= 100.0
    assert constructor_analysis(f1_bundle, -999999) is None

    ham_id = _find_driver_id(f1_bundle, "Hamilton")
    streaks = driver_streaks_analysis(f1_bundle, ham_id)
    assert streaks["longest_podium_streak"] >= streaks["longest_win_streak"] >= 1
    assert 0 <= streaks["current_podium_streak"] <= streaks["longest_podium_streak"]
    assert 0 <= streaks["recent_podiums_10"] <= 10

    empty_streaks = driver_streaks_analysis(f1_bundle, -999999)
    assert all(v == 0 for v in empty_streaks.values())

    single_dom = constructor_dominance_analysis(f1_bundle, constructor_id=merc_id)
    assert single_dom is not None
    assert single_dom["total_wins"] > 0
    assert single_dom["total_podiums"] >= single_dom["total_wins"]
    assert single_dom["total_one_two"] >= 0
    assert single_dom["peak_season"] is not None
    assert not single_dom["seasons"].empty

    all_dom = constructor_dominance_analysis(f1_bundle, constructor_id=None)
    assert all_dom is not None
    assert not all_dom["seasons"].empty
    assert not all_dom["constructor_summary"].empty
    assert all_dom["peak_season"] is not None


def test_qualifying_impact_analysis_sign_and_no_future_warning(
    f1_bundle: F1DataBundle,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        qual_impact, circuit_groups = qualifying_impact_analysis(f1_bundle)

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warnings == []
    assert not qual_impact.empty
    assert not circuit_groups.empty
    assert {"circuitId", "name", "avg_positions_gained", "overtakes_per_race", "entries"}.issubset(
        circuit_groups.columns
    )

    # Synthetic verification of sign convention: finishing ahead of qualifying => positive gained
    synthetic_bundle = F1DataBundle(
        results=pd.DataFrame(
            {
                "raceId": [1, 2],
                "driverId": [10, 10],
                "positionOrder": [5, 6],
                "points": [10.0, 8.0],
            }
        ),
        races=pd.DataFrame({"raceId": [1, 2], "circuitId": [100, 200]}),
        drivers=pd.DataFrame(),
        constructors=pd.DataFrame(),
        circuits=pd.DataFrame({"circuitId": [100, 200], "name": ["Gainer GP", "Loser GP"]}),
        status=pd.DataFrame(),
        qualifying=pd.DataFrame({"raceId": [1, 2], "driverId": [10, 10], "position": [10, 2]}),
        pit_stops=None,
        lap_times=None,
        finished_status_ids=frozenset({1}),
        driver_name_to_id={},
        driver_id_to_name={},
        constructor_name_to_id={},
        constructor_id_to_name={},
        circuit_name_to_id={},
        circuit_id_to_name={},
        modern_drivers=[],
        modern_constructors=[],
        modern_circuits=[],
    )
    _, synth_circuits = qualifying_impact_analysis(synthetic_bundle)
    gained_by_name = dict(
        zip(synth_circuits["name"], synth_circuits["avg_positions_gained"], strict=True)
    )
    assert gained_by_name["Gainer GP"] == 5.0
    assert gained_by_name["Loser GP"] == -4.0
