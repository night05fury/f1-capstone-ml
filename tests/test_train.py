"""Unit tests for train.py leakage-free pre-race feature pipeline and model metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from f1_engine.config import METADATA_PATH, MODEL_FEATURES, MODERN_ERA_START_YEAR
from f1_engine.features import (
    DEFAULT_CONSTRUCTOR_POINTS,
    DEFAULT_CONSTRUCTOR_RELIABILITY_RISK,
    build_prerace_feature_frame,
)
from train import build_training_dataframe


def test_build_training_dataframe_real_dataset_invariants() -> None:
    df = build_training_dataframe()
    assert not df.empty
    assert (df["year"] >= MODERN_ERA_START_YEAR).all()
    assert (df["grid"] == 0).sum() == 0
    assert len(MODEL_FEATURES) == 11
    assert set(MODEL_FEATURES).issubset(df.columns)
    assert "Podium" in df.columns
    assert "positionOrder" in df.columns
    assert set(df["Podium"].unique()).issubset({0, 1})
    assert not df[[*MODEL_FEATURES, "Podium", "positionOrder"]].isna().any().any()


def test_prerace_frame_zero_teammate_and_future_leakage(tmp_path: Path) -> None:
    """Verify zero same-race teammate leakage, zero future leakage, and grid=0 remapping."""
    status_df = pd.DataFrame(
        [
            {"statusId": 1, "status": "Finished"},
            {"statusId": 5, "status": "Engine"},
            {"statusId": 11, "status": "+1 Lap"},
            {"statusId": 88, "status": "+10 Laps"},
        ]
    )
    # Intentionally written in reverse chronological order
    races_df = pd.DataFrame(
        [
            {"raceId": 3, "year": 2022, "round": 1, "circuitId": 9, "date": "2022-03-20"},
            {"raceId": 2, "year": 2021, "round": 1, "circuitId": 9, "date": "2021-03-28"},
            {"raceId": 1, "year": 2020, "round": 1, "circuitId": 9, "date": "2020-07-05"},
        ]
    )
    # Two teammates (driverId 100 and 101) for constructorId 50 in every race
    results_df = pd.DataFrame(
        [
            # Race 3 (2022): driver 100 pit-lane start (grid=0 -> 20) & Engine DNF;
            # driver 101 finishes P2 (18 pts).
            {
                "raceId": 3,
                "driverId": 100,
                "constructorId": 50,
                "grid": 0,
                "positionOrder": 19,
                "points": 0.0,
                "statusId": 5,
            },
            {
                "raceId": 3,
                "driverId": 101,
                "constructorId": 50,
                "grid": 2,
                "positionOrder": 2,
                "points": 18.0,
                "statusId": 1,
            },
            # Race 2 (2021): both lapped finishers (+1 Lap, +10 Laps -> NOT DNFs)
            {
                "raceId": 2,
                "driverId": 100,
                "constructorId": 50,
                "grid": 8,
                "positionOrder": 8,
                "points": 4.0,
                "statusId": 11,
            },
            {
                "raceId": 2,
                "driverId": 101,
                "constructorId": 50,
                "grid": 12,
                "positionOrder": 12,
                "points": 0.0,
                "statusId": 88,
            },
            # Race 1 (2020): driver 100 wins (25 pts, Finished);
            # driver 101 has Engine DNF (0 pts).
            {
                "raceId": 1,
                "driverId": 100,
                "constructorId": 50,
                "grid": 1,
                "positionOrder": 1,
                "points": 25.0,
                "statusId": 1,
            },
            {
                "raceId": 1,
                "driverId": 101,
                "constructorId": 50,
                "grid": 4,
                "positionOrder": 20,
                "points": 0.0,
                "statusId": 5,
            },
        ]
    )
    qualifying_df = pd.DataFrame(
        [
            {"raceId": 1, "driverId": 100, "q1": "1:20.000", "q2": "1:19.500", "q3": "1:19.000"},
            {"raceId": 1, "driverId": 101, "q1": "1:20.400", "q2": "1:19.900", "q3": "\\N"},
            {"raceId": 2, "driverId": 100, "q1": "1:21.000", "q2": "\\N", "q3": "\\N"},
            {"raceId": 2, "driverId": 101, "q1": "1:21.500", "q2": "\\N", "q3": "\\N"},
            {"raceId": 3, "driverId": 100, "q1": "1:20.000", "q2": "\\N", "q3": "\\N"},
            {"raceId": 3, "driverId": 101, "q1": "1:18.500", "q2": "1:18.200", "q3": "1:18.000"},
        ]
    )
    pit_stops_df = pd.DataFrame(
        [
            {"raceId": 1, "driverId": 100, "milliseconds": 23000},
            {"raceId": 2, "driverId": 100, "milliseconds": 25000},
            {"raceId": 3, "driverId": 101, "milliseconds": 22000},
        ]
    )
    driver_standings_df = pd.DataFrame(
        [
            {"raceId": 1, "driverId": 100, "position": 1},
            {"raceId": 1, "driverId": 101, "position": 20},
        ]
    )
    constructor_standings_df = pd.DataFrame(
        [
            {"raceId": 1, "constructorId": 50, "position": 1},
        ]
    )

    status_df.to_csv(tmp_path / "status.csv", index=False)
    races_df.to_csv(tmp_path / "races.csv", index=False)
    results_df.to_csv(tmp_path / "results.csv", index=False)
    qualifying_df.to_csv(tmp_path / "qualifying.csv", index=False)
    pit_stops_df.to_csv(tmp_path / "pit_stops.csv", index=False)
    driver_standings_df.to_csv(tmp_path / "driver_standings.csv", index=False)
    constructor_standings_df.to_csv(tmp_path / "constructor_standings.csv", index=False)

    df = build_prerace_feature_frame(datasets_dir=tmp_path, start_year=2020)
    assert len(df) == 6
    assert set(MODEL_FEATURES).issubset(df.columns)
    assert not df[list(MODEL_FEATURES)].isna().any().any()

    # grid == 0 in 2022 must be remapped to 20
    assert (df["grid"] == 0).sum() == 0
    row_2022_d100 = df[(df["year"] == 2022) & (df["driverId"] == 100)].iloc[0]
    assert row_2022_d100["grid"] == 20.0

    # Race 1 (2020): BOTH teammates must see neutral defaults (no teammate or future leakage)
    r2020 = df[df["year"] == 2020]
    assert r2020["constructor_reliability_risk"].tolist() == pytest.approx(
        [DEFAULT_CONSTRUCTOR_RELIABILITY_RISK, DEFAULT_CONSTRUCTOR_RELIABILITY_RISK]
    )
    assert r2020["constructor_rolling_points"].tolist() == pytest.approx(
        [DEFAULT_CONSTRUCTOR_POINTS, DEFAULT_CONSTRUCTOR_POINTS]
    )

    # Race 2 (2021): BOTH teammates must see identical strictly prior Race 1 stats:
    # 1 DNF out of 2 entries -> 50.0% risk; mean points (25 + 0) / 2 = 12.5
    r2021 = df[df["year"] == 2021]
    assert r2021["constructor_reliability_risk"].tolist() == pytest.approx([50.0, 50.0])
    assert r2021["constructor_rolling_points"].tolist() == pytest.approx([12.5, 12.5])

    # Race 3 (2022): BOTH teammates must see strictly prior Race 1 + Race 2 (4 entries):
    # 1 DNF out of 4 (lapped finishers +1/+10 Laps are NOT DNFs) -> 25.0% risk;
    # mean points (25 + 0 + 4 + 0) / 4 = 7.25
    r2022 = df[df["year"] == 2022]
    assert r2022["constructor_reliability_risk"].tolist() == pytest.approx([25.0, 25.0])
    assert r2022["constructor_rolling_points"].tolist() == pytest.approx([7.25, 7.25])


def test_model_metadata_contains_podium_and_position_metrics() -> None:
    assert METADATA_PATH.exists(), f"Missing metadata artifact at {METADATA_PATH}"
    with METADATA_PATH.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    assert metadata["features"] == list(MODEL_FEATURES)
    assert len(metadata["features"]) == 11

    # Podium classifier metrics
    assert isinstance(metadata["model_name"], str) and metadata["model_name"]
    clf_metrics = metadata["metrics"]
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "log_loss", "brier_score"):
        assert key in clf_metrics
        assert isinstance(clf_metrics[key], (int, float))
    assert 0.5 < clf_metrics["roc_auc"] <= 1.0

    # Finish-position regressor metrics
    assert "position_model" in metadata
    pos_meta = metadata["position_model"]
    assert isinstance(pos_meta["model_name"], str) and pos_meta["model_name"]
    pos_metrics = pos_meta["metrics"]
    for key in ("mae", "rmse", "r2"):
        assert key in pos_metrics
        assert isinstance(pos_metrics[key], (int, float))
    assert pos_metrics["mae"] > 0.0
    assert pos_metrics["rmse"] > 0.0
    assert len(pos_meta["candidates"]) >= 1
