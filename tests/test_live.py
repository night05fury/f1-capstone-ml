"""Offline-deterministic unit tests for f1_engine.live."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest

from f1_engine import live
from f1_engine.data import F1DataBundle, load_model_artifacts, load_position_model
from f1_engine.features import PreRaceFeatureStore
from f1_engine.live import (
    PRACTICE_PACE_COLUMNS,
    PREDICTION_COLUMNS,
    REACTION_HISTORY_COLUMNS,
    REACTION_SUMMARY_COLUMNS,
    SCENARIO_PRESETS,
    build_fallback_weekend_grid,
    compute_session_reactions,
    fetch_live_standings,
    fetch_openf1_meetings,
    fetch_season_calendar,
    fetch_session_practice_pace,
    get_next_or_latest_race,
    predict_weekend_grid,
)


def test_fetch_season_calendar_year_fallback_and_upcoming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    today_utc = datetime.now(timezone.utc).date()
    past_date = (today_utc - timedelta(days=30)).isoformat()
    future_date = (today_utc + timedelta(days=30)).isoformat()

    def fake_fetch_json(url: str, timeout: float = 8.0) -> Any | None:
        if url.endswith("/2027.json"):
            return {"MRData": {"RaceTable": {"Races": []}}}
        if url.endswith("/2026.json"):
            return {
                "MRData": {
                    "RaceTable": {
                        "Races": [
                            {
                                "season": "2026",
                                "round": "2",
                                "raceName": "Japanese Grand Prix",
                                "date": future_date,
                                "Circuit": {
                                    "circuitId": "suzuka",
                                    "circuitName": "Suzuka Circuit",
                                    "Location": {
                                        "locality": "Suzuka",
                                        "country": "Japan",
                                    },
                                },
                            },
                            {
                                "season": "2026",
                                "round": "1",
                                "raceName": "Australian Grand Prix",
                                "date": past_date,
                                "Circuit": {
                                    "circuitId": "albert_park",
                                    "circuitName": "Albert Park Grand Prix Circuit",
                                    "Location": {
                                        "locality": "Melbourne",
                                        "country": "Australia",
                                    },
                                },
                            },
                        ]
                    }
                }
            }
        return None

    monkeypatch.setattr(live, "_fetch_json", fake_fetch_json)

    resolved_year, races = fetch_season_calendar(year=2027)
    assert resolved_year == 2026
    assert len(races) == 2
    assert [r["round"] for r in races] == [1, 2]
    assert races[0]["race_name"] == "Australian Grand Prix"
    assert races[0]["is_upcoming"] is False
    assert races[1]["race_name"] == "Japanese Grand Prix"
    assert races[1]["is_upcoming"] is True

    # Next race should be the upcoming round
    next_race = get_next_or_latest_race(races)
    assert next_race is not None
    assert next_race["race_name"] == "Japanese Grand Prix"

    # When all races are in the past, return the latest (final) race
    all_past = [
        {**races[0], "is_upcoming": False},
        {**races[1], "is_upcoming": False},
    ]
    latest_race = get_next_or_latest_race(all_past)
    assert latest_race is not None
    assert latest_race["race_name"] == "Japanese Grand Prix"
    assert get_next_or_latest_race([]) is None


def test_fetch_live_standings_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_json(url: str, timeout: float = 8.0) -> Any | None:
        if "driverStandings.json" in url:
            return {
                "MRData": {
                    "StandingsTable": {
                        "StandingsLists": [
                            {
                                "DriverStandings": [
                                    {
                                        "position": "1",
                                        "Driver": {
                                            "givenName": "Max",
                                            "familyName": "Verstappen",
                                        },
                                    },
                                    {
                                        "position": "2",
                                        "Driver": {
                                            "givenName": "Lando",
                                            "familyName": "Norris",
                                        },
                                    },
                                    {
                                        "position": "3",
                                        "Driver": {
                                            "givenName": "Charles",
                                            "familyName": "Leclerc",
                                        },
                                    },
                                ]
                            }
                        ]
                    }
                }
            }
        if "constructorStandings.json" in url:
            return {
                "MRData": {
                    "StandingsTable": {
                        "StandingsLists": [
                            {
                                "ConstructorStandings": [
                                    {
                                        "position": "1",
                                        "Constructor": {"name": "McLaren"},
                                    },
                                    {
                                        "position": "2",
                                        "Constructor": {"name": "Ferrari"},
                                    },
                                    {
                                        "position": "3",
                                        "Constructor": {"name": "Red Bull"},
                                    },
                                ]
                            }
                        ]
                    }
                }
            }
        return None

    monkeypatch.setattr(live, "_fetch_json", fake_fetch_json)

    driver_map, constructor_map = fetch_live_standings(year=2026)
    assert driver_map == {
        "max verstappen": 1,
        "lando norris": 2,
        "charles leclerc": 3,
    }
    assert constructor_map == {
        "mclaren": 1,
        "ferrari": 2,
        "red bull": 3,
    }
    assert all(isinstance(v, int) for v in driver_map.values())
    assert all(isinstance(v, int) for v in constructor_map.values())


def test_fetch_openf1_meetings_filters_testing_and_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch_json(url: str, timeout: float = 8.0) -> Any | None:
        if "meetings?year=2026" in url:
            return [
                {
                    "meeting_key": 1001,
                    "meeting_name": "Pre-Season Testing",
                    "meeting_official_name": "FORMULA 1 ARAMCO PRE-SEASON TESTING 2026",
                    "circuit_short_name": "Sakhir",
                    "country_name": "Bahrain",
                    "location": "Sakhir",
                    "date_start": "2026-02-20T07:00:00+00:00",
                    "date_end": "2026-02-22T16:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": False,
                },
                {
                    "meeting_key": 1002,
                    "meeting_name": "Emilia Romagna Grand Prix",
                    "meeting_official_name": "Cancelled GP",
                    "circuit_short_name": "Imola",
                    "country_name": "Italy",
                    "location": "Imola",
                    "date_start": "2026-03-01T12:00:00+00:00",
                    "date_end": "2026-03-03T16:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": True,
                },
                {
                    "meeting_key": 1003,
                    "meeting_name": "Bahrain Grand Prix",
                    "meeting_official_name": "FORMULA 1 GULF AIR BAHRAIN GRAND PRIX 2026",
                    "circuit_short_name": "Sakhir",
                    "country_name": "Bahrain",
                    "location": "Sakhir",
                    "date_start": "2026-03-06T11:30:00+00:00",
                    "date_end": "2026-03-08T17:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": False,
                },
                {
                    "meeting_key": 1004,
                    "meeting_name": "Saudi Arabian Grand Prix",
                    "meeting_official_name": "FORMULA 1 STC SAUDI ARABIAN GRAND PRIX 2026",
                    "circuit_short_name": "Jeddah",
                    "country_name": "Saudi Arabia",
                    "location": "Jeddah",
                    "date_start": "2026-03-20T13:30:00+00:00",
                    "date_end": "2026-03-22T19:00:00+00:00",
                    "year": 2026,
                    "is_cancelled": False,
                },
            ]
        return []

    monkeypatch.setattr(live, "_fetch_json", fake_fetch_json)

    resolved_year, meetings = fetch_openf1_meetings(year=2026)
    assert resolved_year == 2026
    assert len(meetings) == 2

    names = [m["meeting_name"] for m in meetings]
    assert "Pre-Season Testing" not in names
    assert "Emilia Romagna Grand Prix" not in names
    assert set(names) == {"Bahrain Grand Prix", "Saudi Arabian Grand Prix"}
    assert {m["round"] for m in meetings} == {1, 2}


def test_fetch_session_practice_pace_filters_pit_out_and_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drivers_payload = [
        {
            "driver_number": 1,
            "first_name": "Max",
            "last_name": "Verstappen",
            "full_name": "Max VERSTAPPEN",
            "name_acronym": "VER",
            "team_name": "Red Bull Racing",
            "team_colour": "3671C6",
        },
        {
            "driver_number": 4,
            "first_name": "Lando",
            "last_name": "Norris",
            "full_name": "Lando NORRIS",
            "name_acronym": "NOR",
            "team_name": "McLaren",
            "team_colour": "FF8000",
        },
        {
            "driver_number": 16,
            "first_name": "Charles",
            "last_name": "Leclerc",
            "full_name": "Charles LECLERC",
            "name_acronym": "LEC",
            "team_name": "Ferrari",
            "team_colour": "E8002D",
        },
    ]

    # VER: valid laps [80.0, 82.0, 84.0] -> best=80.0, median=82.0
    # NOR: valid laps [80.8, 81.0, 81.2] -> best=80.8, median=81.0 (faster long-run!)
    # LEC: valid laps [81.6, 82.4]       -> best=81.6, median=82.0
    laps_payload = [
        # Filtered out: pit-out lap, None duration, slow outlier, too-fast outlier
        {"driver_number": 1, "lap_duration": 78.0, "is_pit_out_lap": True},
        {"driver_number": 1, "lap_duration": None, "is_pit_out_lap": False},
        {"driver_number": 1, "lap_duration": 245.5, "is_pit_out_lap": False},
        {"driver_number": 1, "lap_duration": 35.0, "is_pit_out_lap": False},
        # Valid VER laps
        {"driver_number": 1, "lap_duration": 80.0, "is_pit_out_lap": False},
        {"driver_number": 1, "lap_duration": 82.0, "is_pit_out_lap": False},
        {"driver_number": 1, "lap_duration": 84.0, "is_pit_out_lap": False},
        # Valid NOR laps + pit-out lap
        {"driver_number": 4, "lap_duration": 79.0, "is_pit_out_lap": True},
        {"driver_number": 4, "lap_duration": 80.8, "is_pit_out_lap": False},
        {"driver_number": 4, "lap_duration": 81.0, "is_pit_out_lap": False},
        {"driver_number": 4, "lap_duration": 81.2, "is_pit_out_lap": False},
        # Valid LEC laps + slow outlier
        {"driver_number": 16, "lap_duration": 205.0, "is_pit_out_lap": False},
        {"driver_number": 16, "lap_duration": 81.6, "is_pit_out_lap": False},
        {"driver_number": 16, "lap_duration": 82.4, "is_pit_out_lap": False},
    ]

    def fake_fetch_json(url: str, timeout: float = 8.0) -> Any | None:
        if "/drivers?" in url:
            return drivers_payload
        if "/laps?" in url:
            return laps_payload
        return None

    monkeypatch.setattr(live, "_fetch_json", fake_fetch_json)

    df = fetch_session_practice_pace(session_key=9999)
    assert list(df.columns) == PRACTICE_PACE_COLUMNS
    assert len(df) == 3
    assert df["practice_rank"].tolist() == [1, 2, 3]
    assert df["code"].tolist() == ["VER", "NOR", "LEC"]
    assert df["lap_count"].tolist() == [3, 3, 2]

    # Single-lap gap relative to min_best = 80.0
    assert df["gap_to_fastest_pct"].tolist() == pytest.approx([0.0, 1.0, 2.0], abs=1e-3)

    # Long-run gap relative to min_median = 81.0 (NOR has fastest median)
    expected_long_run = [
        round(((82.0 - 81.0) / 81.0) * 100.0, 3),
        0.0,
        round(((82.0 - 81.0) / 81.0) * 100.0, 3),
    ]
    assert df["long_run_gap_pct"].tolist() == pytest.approx(expected_long_run, abs=1e-3)

    # Blended gap = 0.65 * single-lap + 0.35 * long-run
    expected_blended = [
        round(0.65 * g + 0.35 * lr, 3)
        for g, lr in zip([0.0, 1.0, 2.0], expected_long_run, strict=True)
    ]
    assert df["blended_gap_pct"].tolist() == pytest.approx(expected_blended, abs=1e-3)


def test_build_fallback_weekend_grid(
    f1_bundle: F1DataBundle,
    feature_store: PreRaceFeatureStore,
) -> None:
    grid_df = build_fallback_weekend_grid(
        bundle=f1_bundle,
        feature_store=feature_store,
        circuit_name="Silverstone",
    )

    assert list(grid_df.columns) == PRACTICE_PACE_COLUMNS
    assert len(grid_df) == 20
    assert grid_df["practice_rank"].tolist() == list(range(1, 21))
    assert grid_df["gap_to_fastest_pct"].iloc[0] == pytest.approx(0.0)
    assert np.all(np.diff(grid_df["gap_to_fastest_pct"].to_numpy(dtype=float)) >= -1e-9)
    assert grid_df["driver_name"].nunique() == 20


def test_predict_weekend_grid_with_rookie_and_known_drivers(
    f1_bundle: F1DataBundle,
    feature_store: PreRaceFeatureStore,
) -> None:
    model, feature_cols, _ = load_model_artifacts()
    position_model = load_position_model()

    session_pace_df = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "driver_name": "Max Verstappen",
                "code": "VER",
                "team_name": "Red Bull Racing",
                "team_colour": "#3671C6",
                "best_lap_s": 88.120,
                "median_lap_s": 89.200,
                "lap_count": 18,
                "gap_to_fastest_pct": 0.000,
                "long_run_gap_pct": 0.000,
                "blended_gap_pct": 0.000,
                "practice_rank": 1,
            },
            {
                "driver_number": 12,
                "driver_name": "Andrea Kimi Antonelli",
                "code": "ANT",
                "team_name": "Mercedes-AMG Petronas",
                "team_colour": "#27F4D2",
                "best_lap_s": 88.450,
                "median_lap_s": 89.600,
                "lap_count": 20,
                "gap_to_fastest_pct": 0.374,
                "long_run_gap_pct": 0.448,
                "blended_gap_pct": 0.400,
                "practice_rank": 2,
            },
            {
                "driver_number": 44,
                "driver_name": "Lewis Hamilton",
                "code": "HAM",
                "team_name": "Scuderia Ferrari",
                "team_colour": "#E8002D",
                "best_lap_s": 88.610,
                "median_lap_s": 89.750,
                "lap_count": 19,
                "gap_to_fastest_pct": 0.556,
                "long_run_gap_pct": 0.617,
                "blended_gap_pct": 0.577,
                "practice_rank": 3,
            },
            {
                "driver_number": 5,
                "driver_name": "Gabriel Bortoleto",
                "code": "BOR",
                "team_name": "Kick Sauber",
                "team_colour": "#52E252",
                "best_lap_s": 89.900,
                "median_lap_s": 91.200,
                "lap_count": 16,
                "gap_to_fastest_pct": 2.020,
                "long_run_gap_pct": 2.242,
                "blended_gap_pct": 2.098,
                "practice_rank": 15,
            },
        ]
    )

    preds = predict_weekend_grid(
        model=model,
        position_model=position_model,
        feature_cols=feature_cols,
        feature_store=feature_store,
        bundle=f1_bundle,
        circuit_name="Silverstone",
        session_pace_df=session_pace_df,
        weather="Dry",
        tyre="Balanced",
        live_driver_standings={"max verstappen": 1, "lewis hamilton": 5},
        live_constructor_standings={"red bull": 1, "mercedes": 3, "ferrari": 2},
    )

    assert list(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == 4
    assert set(preds["Driver"]) == {
        "Max Verstappen",
        "Andrea Kimi Antonelli",
        "Lewis Hamilton",
        "Gabriel Bortoleto",
    }
    assert preds["Projected_Pos"].tolist() == [1, 2, 3, 4]
    assert preds["Podium_Chance_Pct"].between(0.0, 100.0).all()
    assert preds["Win_Chance_Pct"].between(0.0, 100.0).all()
    assert preds["Win_Chance_Pct"].sum() == pytest.approx(100.0, abs=0.5)
    assert preds["Predicted_Finish"].between(1.0, 20.0).all()
    assert all(isinstance(kf, str) and len(kf.strip()) > 0 for kf in preds["Key_Factor"])


def test_compute_session_reactions_shifts_and_history() -> None:
    def _make_stage(rows: list[tuple[str, str, str, float, float, int]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Driver": drv,
                    "Code": code,
                    "Team": team,
                    "Podium_Chance_Pct": pod,
                    "Predicted_Finish": fin,
                    "Projected_Pos": pos,
                }
                for drv, code, team, pod, fin, pos in rows
            ]
        )

    pre_weekend = _make_stage(
        [
            ("Driver Surging", "SUR", "Team A", 40.0, 4.0, 4),
            ("Driver Rising", "RIS", "Team B", 50.0, 3.0, 3),
            ("Driver Steady", "STD", "Team C", 55.0, 2.0, 2),
            ("Driver Slipping", "SLP", "Team D", 35.0, 5.0, 5),
            ("Driver Dropping", "DRP", "Team E", 65.0, 1.0, 1),
        ]
    )
    fp1 = _make_stage(
        [
            ("Driver Surging", "SUR", "Team A", 44.0, 3.5, 3),
            ("Driver Rising", "RIS", "Team B", 51.0, 2.8, 2),
            ("Driver Steady", "STD", "Team C", 55.2, 2.0, 1),
            ("Driver Slipping", "SLP", "Team D", 34.0, 5.2, 5),
            ("Driver Dropping", "DRP", "Team E", 60.0, 3.0, 4),
        ]
    )
    fp2 = _make_stage(
        [
            ("Driver Surging", "SUR", "Team A", 52.0, 2.1, 1),  # +12.0 total, +8.0 last, pos_shift +3
            ("Driver Steady", "STD", "Team C", 55.5, 2.2, 2),  # +0.5 total, +0.3 last, pos_shift 0
            ("Driver Rising", "RIS", "Team B", 53.0, 2.5, 3),  # +3.0 total, +2.0 last, pos_shift 0
            ("Driver Dropping", "DRP", "Team E", 56.0, 4.0, 4),  # -9.0 total, -4.0 last, pos_shift -3
            ("Driver Slipping", "SLP", "Team D", 32.0, 5.5, 5),  # -3.0 total, -2.0 last, pos_shift 0
        ]
    )

    summary_df, history_long_df = compute_session_reactions(
        {
            "Pre-Weekend": pre_weekend,
            "Practice 1": fp1,
            "Practice 2": fp2,
        }
    )

    assert list(summary_df.columns) == REACTION_SUMMARY_COLUMNS
    assert list(history_long_df.columns) == REACTION_HISTORY_COLUMNS
    assert len(summary_df) == 5
    assert len(history_long_df) == 3 * 5
    assert history_long_df["Stage_Order"].unique().tolist() == [1, 2, 3]

    by_driver = summary_df.set_index("Driver")

    assert by_driver.loc["Driver Surging", "Total_Shift_Pct"] == pytest.approx(12.0)
    assert by_driver.loc["Driver Surging", "Last_Step_Shift_Pct"] == pytest.approx(8.0)
    assert by_driver.loc["Driver Surging", "Pos_Shift"] == 3
    assert "Surging" in by_driver.loc["Driver Surging", "Reaction"]

    assert by_driver.loc["Driver Rising", "Total_Shift_Pct"] == pytest.approx(3.0)
    assert by_driver.loc["Driver Rising", "Last_Step_Shift_Pct"] == pytest.approx(2.0)
    assert by_driver.loc["Driver Rising", "Pos_Shift"] == 0
    assert "Rising" in by_driver.loc["Driver Rising", "Reaction"]

    assert by_driver.loc["Driver Steady", "Total_Shift_Pct"] == pytest.approx(0.5)
    assert by_driver.loc["Driver Steady", "Last_Step_Shift_Pct"] == pytest.approx(0.3)
    assert by_driver.loc["Driver Steady", "Pos_Shift"] == 0
    assert "Steady" in by_driver.loc["Driver Steady", "Reaction"]

    assert by_driver.loc["Driver Slipping", "Total_Shift_Pct"] == pytest.approx(-3.0)
    assert by_driver.loc["Driver Slipping", "Last_Step_Shift_Pct"] == pytest.approx(-2.0)
    assert by_driver.loc["Driver Slipping", "Pos_Shift"] == 0
    assert "Slipping" in by_driver.loc["Driver Slipping", "Reaction"]

    assert by_driver.loc["Driver Dropping", "Total_Shift_Pct"] == pytest.approx(-9.0)
    assert by_driver.loc["Driver Dropping", "Last_Step_Shift_Pct"] == pytest.approx(-4.0)
    assert by_driver.loc["Driver Dropping", "Pos_Shift"] == -3
    assert "Dropping" in by_driver.loc["Driver Dropping", "Reaction"]


def test_scenario_presets_valid() -> None:
    assert len(SCENARIO_PRESETS) > 0
    required_keys = {"weather", "tyre", "pit", "form", "risk", "aggro", "pressure", "description"}
    valid_weathers = {"Dry", "Mixed", "Wet"}
    valid_tyres = {"Conservative", "Balanced", "Aggressive"}

    for name, preset in SCENARIO_PRESETS.items():
        assert isinstance(name, str) and name.strip()
        assert required_keys.issubset(preset.keys())
        assert preset["weather"] in valid_weathers
        assert preset["tyre"] in valid_tyres
        assert 1 <= preset["pit"] <= 10
        for slider in ("form", "risk", "aggro", "pressure"):
            assert 0 <= preset[slider] <= 100
        assert isinstance(preset["description"], str) and len(preset["description"].strip()) > 0
