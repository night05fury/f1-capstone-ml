"""Unit tests for f1_engine.simulation helpers, strategy, Monte Carlo, and sweeps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_engine.config import DEFAULT_DNF_RATE, MODEL_FEATURES
from f1_engine.data import F1DataBundle
from f1_engine.features import PreRaceFeatureStore
from f1_engine.simulation import (
    build_base_input,
    clip_probability_pct,
    encode_tyre,
    encode_weather,
    expected_points,
    expected_position,
    get_actual_dnf_rate,
    monte_carlo,
    official_points_for_position,
    parameter_sensitivity_analysis,
    predict_dnf_probability,
    predict_grid_positions,
    predict_grid_probabilities,
    ratio_to_pct,
    run_grid_simulation,
    strategy_adjustment,
    strategy_adjustment_vectorized,
)


class _DummyPodiumModel:
    """Lightweight deterministic classifier implementing predict_proba for tests."""

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        grid = df["grid"].to_numpy(dtype=float)
        form = df["driver_rolling_form"].to_numpy(dtype=float)
        risk = df["constructor_reliability_risk"].to_numpy(dtype=float)
        p1 = np.clip(
            0.85 - 0.035 * (grid - 1.0) + 0.001 * (form - 50.0) - 0.001 * risk,
            0.02,
            0.98,
        )
        return np.column_stack([1.0 - p1, p1])


class _DummyPositionModel:
    """Lightweight deterministic regressor implementing predict for tests."""

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        grid = df["grid"].to_numpy(dtype=float)
        qual_gap = df["qualifying_gap_pct"].to_numpy(dtype=float)
        return 0.75 * grid + 0.6 * qual_gap + 0.5


def test_encoders_valid_and_invalid() -> None:
    assert encode_weather("Dry") == 0
    assert encode_weather("Mixed") == 1
    assert encode_weather("Wet") == 2
    with pytest.raises(ValueError, match="Unknown weather"):
        encode_weather("Snow")

    assert encode_tyre("Conservative") == 0
    assert encode_tyre("Balanced") == 1
    assert encode_tyre("Aggressive") == 2
    with pytest.raises(ValueError, match="Unknown tyre"):
        encode_tyre("UltraSoft")


def test_probability_position_and_points_helpers() -> None:
    assert clip_probability_pct(-10.0) == 0.0
    assert clip_probability_pct(42.5) == 42.5
    assert clip_probability_pct(150.0) == 100.0

    assert ratio_to_pct(0.0) == 0.0
    assert ratio_to_pct(0.65) == 65.0
    assert ratio_to_pct(1.5) == 100.0
    assert ratio_to_pct(-0.2) == 0.0

    assert official_points_for_position(1) == 25
    assert official_points_for_position(2) == 18
    assert official_points_for_position(3) == 15
    assert official_points_for_position(10) == 1
    assert official_points_for_position(11) == 0
    assert official_points_for_position(20) == 0

    assert expected_position(95.0) == 1
    assert expected_position(80.0) == 2
    assert expected_position(65.0) == 3
    assert expected_position(50.0) == 4
    assert expected_position(40.0) == 5
    assert expected_position(30.0) == 7
    assert expected_position(20.0) == 9
    assert expected_position(10.0) == 12
    assert expected_position(5.0) == 15
    assert expected_position(1.0) == 18

    for prob in (1.0, 20.0, 50.0, 75.0, 95.0):
        assert expected_points(prob) == float(official_points_for_position(expected_position(prob)))


@pytest.mark.parametrize("weather", ["Dry", "Mixed", "Wet"])
@pytest.mark.parametrize("tyre", ["Conservative", "Balanced", "Aggressive"])
def test_strategy_adjustment_scalar_and_vectorized_parity(weather: str, tyre: str) -> None:
    grids = np.arange(1, 21)
    kwargs = {
        "weather": weather,
        "tyre": tyre,
        "pit": 7,
        "form": 68,
        "risk": 22,
        "aggro": 60,
        "pressure": 40,
    }

    vec_deltas, vec_sample_effects = strategy_adjustment_vectorized(grids, **kwargs)
    scalar_deltas = []
    first_effects = None
    for idx, grid in enumerate(grids):
        delta, effects = strategy_adjustment(int(grid), **kwargs)
        scalar_deltas.append(delta)
        if idx == 0:
            first_effects = effects

    assert np.allclose(vec_deltas, np.asarray(scalar_deltas, dtype=float))
    assert vec_sample_effects == first_effects


def test_monte_carlo_determinism_and_bounds() -> None:
    res1 = monte_carlo(55.0, n_simulations=2000, seed=42)
    res2 = monte_carlo(55.0, n_simulations=2000, seed=42)
    assert res1 == res2

    assert res1["n_simulations"] == 2000
    assert 0.0 <= res1["p10"] <= res1["p50"] <= res1["p90"] <= 100.0
    assert 0.0 <= res1["podium_rate"] <= 100.0
    assert 0.0 <= res1["mean"] <= 100.0
    assert res1["std"] >= 0.0


def test_dnf_rate_and_prediction_bounds(f1_bundle: F1DataBundle) -> None:
    overall_rate = get_actual_dnf_rate(f1_bundle.results, f1_bundle.finished_status_ids)
    assert 0.0 <= overall_rate <= 1.0

    sample_driver_id = next(iter(f1_bundle.driver_name_to_id.values()))
    driver_rate = get_actual_dnf_rate(
        f1_bundle.results, f1_bundle.finished_status_ids, driver_id=sample_driver_id
    )
    assert 0.0 <= driver_rate <= 1.0

    missing_rate = get_actual_dnf_rate(
        f1_bundle.results, f1_bundle.finished_status_ids, driver_id=-999999
    )
    assert missing_rate == DEFAULT_DNF_RATE

    low_dnf = predict_dnf_probability(reliability_risk=0, constructor_dnf_rate=0.15)
    high_dnf = predict_dnf_probability(reliability_risk=80, constructor_dnf_rate=0.15)
    extreme_dnf = predict_dnf_probability(reliability_risk=100, constructor_dnf_rate=0.95)
    assert 0.0 <= low_dnf <= high_dnf <= 100.0
    assert 0.0 <= extreme_dnf <= 100.0


def test_build_base_input_with_and_without_feature_store(
    feature_store: PreRaceFeatureStore,
) -> None:
    neutral = build_base_input(
        driver_id=1,
        constructor_id=131,
        circuit_id=9,
        grid=0,
        feature_store=None,
        recent_form_override=72.0,
        reliability_risk_override=12.0,
        pit_crew_rating=8.0,
    )
    assert list(neutral.keys()) == list(MODEL_FEATURES)
    assert neutral["grid"] == 20.0
    assert neutral["driver_rolling_form"] == 72.0
    assert neutral["constructor_reliability_risk"] == 12.0
    assert all(np.isfinite(v) for v in neutral.values())

    sample_driver = next(iter(feature_store.driver_stats))
    sample_ctor = next(iter(feature_store.constructor_stats))
    from_store = build_base_input(
        driver_id=sample_driver,
        constructor_id=sample_ctor,
        circuit_id=9,
        grid=3,
        feature_store=feature_store,
    )
    assert list(from_store.keys()) == list(MODEL_FEATURES)
    assert from_store["grid"] == 3.0
    assert from_store["qualifying_gap_pct"] == pytest.approx(
        feature_store.grid_median_qual_gap[3]
    )
    assert all(np.isfinite(v) for v in from_store.values())


def test_predict_grid_positions_and_probabilities(
    feature_store: PreRaceFeatureStore,
) -> None:
    base_input = build_base_input(
        driver_id=1,
        constructor_id=131,
        circuit_id=9,
        grid=3,
        feature_store=feature_store,
    )

    # Empty grid sweep
    assert len(predict_grid_positions(_DummyPositionModel(), MODEL_FEATURES, base_input, [])) == 0
    assert len(predict_grid_probabilities(_DummyPodiumModel(), MODEL_FEATURES, base_input, [])) == 0

    # Fallback when position_model is None
    fallback_pos = predict_grid_positions(None, MODEL_FEATURES, base_input, [1, 5, 20])
    assert np.allclose(fallback_pos, [1.0, 5.0, 20.0])

    # With position regressor + feature_store
    pos_model = _DummyPositionModel()
    preds = predict_grid_positions(
        pos_model,
        MODEL_FEATURES,
        base_input,
        grid_positions=range(1, 21),
        feature_store=feature_store,
    )
    assert preds.shape == (20,)
    assert np.all((preds >= 1.0) & (preds <= 20.0))
    assert preds[0] < preds[-1]


def test_run_grid_simulation_and_sensitivity_analysis(
    feature_store: PreRaceFeatureStore,
) -> None:
    model = _DummyPodiumModel()
    pos_model = _DummyPositionModel()
    base_input = build_base_input(
        driver_id=1,
        constructor_id=131,
        circuit_id=9,
        grid=3,
        feature_store=feature_store,
    )

    # 1) Without position_model (fallback to expected_position / expected_points)
    grid_df_fallback = run_grid_simulation(
        model=model,
        feature_cols=MODEL_FEATURES,
        base_input=base_input,
        weather="Dry",
        tyre="Balanced",
        pit=6,
        form=60,
        risk=15,
        aggro=55,
        pressure=45,
        feature_store=feature_store,
    )
    assert len(grid_df_fallback) == 20
    assert list(grid_df_fallback.columns) == [
        "Grid",
        "Base_Prob",
        "Adjusted_Prob",
        "Expected_Pos",
        "Expected_Points",
    ]
    assert grid_df_fallback["Grid"].tolist() == list(range(1, 21))
    assert ((grid_df_fallback["Base_Prob"] >= 0.0) & (grid_df_fallback["Base_Prob"] <= 100.0)).all()
    assert (
        (grid_df_fallback["Adjusted_Prob"] >= 0.0) & (grid_df_fallback["Adjusted_Prob"] <= 100.0)
    ).all()

    # 2) With position_model + feature_store
    grid_df = run_grid_simulation(
        model=model,
        feature_cols=MODEL_FEATURES,
        base_input=base_input,
        weather="Dry",
        tyre="Balanced",
        pit=6,
        form=60,
        risk=15,
        aggro=55,
        pressure=45,
        position_model=pos_model,
        feature_store=feature_store,
    )
    assert len(grid_df) == 20
    assert ((grid_df["Expected_Pos"] >= 1.0) & (grid_df["Expected_Pos"] <= 20.0)).all()
    expected_pts_check = [
        float(official_points_for_position(int(round(float(p)))))
        for p in predict_grid_positions(
            pos_model, MODEL_FEATURES, base_input, feature_store=feature_store
        )
    ]
    assert grid_df["Expected_Points"].tolist() == expected_pts_check

    # 3) Parameter sensitivity analysis
    sensitivity = parameter_sensitivity_analysis(
        model=model,
        feature_cols=MODEL_FEATURES,
        base_input=base_input,
        weather="Dry",
        tyre="Balanced",
        pit=6,
        form=60,
        risk=15,
        aggro=55,
        pressure=45,
        n_steps=5,
        feature_store=feature_store,
    )
    assert set(sensitivity.keys()) == {"pit", "form", "risk", "aggro", "pressure"}
    for df in sensitivity.values():
        assert len(df) == 5
        assert list(df.columns) == ["value", "podium_prob", "delta"]
        assert ((df["podium_prob"] >= 0.0) & (df["podium_prob"] <= 100.0)).all()
