"""Unit tests for f1_engine.features parsing, feature store, inference, and explainability."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from f1_engine.config import MODEL_FEATURES
from f1_engine.data import load_model_artifacts
from f1_engine.features import (
    PreRaceFeatureStore,
    build_feature_store,
    build_inference_features,
    explain_prediction,
    parse_lap_time_ms,
)


def test_parse_lap_time_ms_valid_and_missing() -> None:
    assert parse_lap_time_ms("1:23.456") == pytest.approx(83456.0)
    assert parse_lap_time_ms("83.456") == pytest.approx(83456.0)
    assert parse_lap_time_ms("1:01:23.456") == pytest.approx(3683456.0)
    assert parse_lap_time_ms("\\N") is None
    assert parse_lap_time_ms(None) is None
    assert parse_lap_time_ms("") is None
    assert parse_lap_time_ms("NaN") is None
    assert parse_lap_time_ms(float("nan")) is None
    assert parse_lap_time_ms("not-a-time") is None


def test_build_feature_store_returns_populated_store(
    feature_store: PreRaceFeatureStore,
) -> None:
    assert isinstance(feature_store, PreRaceFeatureStore)
    assert len(feature_store.driver_stats) > 0
    assert len(feature_store.constructor_stats) > 0
    assert len(feature_store.driver_circuit_podium_rate) > 0
    assert len(feature_store.constructor_circuit_podium_rate) > 0
    assert set(feature_store.grid_median_qual_gap.keys()) == set(range(1, 21))
    assert all(math.isfinite(v) and v >= 0.0 for v in feature_store.grid_median_qual_gap.values())

    # Direct call also returns an identical populated store
    fresh = build_feature_store()
    assert isinstance(fresh, PreRaceFeatureStore)
    assert len(fresh.driver_stats) == len(feature_store.driver_stats)


def test_build_inference_features_returns_all_11_finite_floats(
    feature_store: PreRaceFeatureStore,
) -> None:
    driver_id = next(iter(feature_store.driver_stats))
    constructor_id = next(iter(feature_store.constructor_stats))

    feats = build_inference_features(
        store=feature_store,
        driver_id=driver_id,
        constructor_id=constructor_id,
        circuit_id=9,
        grid=4,
    )
    assert list(feats.keys()) == list(MODEL_FEATURES)
    assert len(feats) == 11
    for val in feats.values():
        assert isinstance(val, float)
        assert math.isfinite(val)

    # Pit-lane grid=0 remaps to 20.0 and unknown IDs fall back cleanly
    unknown_feats = build_inference_features(
        store=feature_store,
        driver_id=-999999,
        constructor_id=-999999,
        circuit_id=-999999,
        grid=0,
        recent_form_override=80.0,
        reliability_risk_override=10.0,
        pit_crew_rating=9.0,
    )
    assert list(unknown_feats.keys()) == list(MODEL_FEATURES)
    assert unknown_feats["grid"] == 20.0
    assert unknown_feats["driver_rolling_form"] == 80.0
    assert unknown_feats["constructor_reliability_risk"] == 10.0
    assert all(isinstance(v, float) and math.isfinite(v) for v in unknown_feats.values())


def test_explain_prediction_returns_all_11_features(
    feature_store: PreRaceFeatureStore,
) -> None:
    model, feature_cols, _ = load_model_artifacts()
    assert model is not None
    assert list(feature_cols) == list(MODEL_FEATURES)

    driver_id = next(iter(feature_store.driver_stats))
    constructor_id = next(iter(feature_store.constructor_stats))
    feats = build_inference_features(
        store=feature_store,
        driver_id=driver_id,
        constructor_id=constructor_id,
        circuit_id=9,
        grid=2,
    )
    input_df = pd.DataFrame([feats], columns=list(feature_cols))

    explanation = explain_prediction(model=model, feature_cols=feature_cols, input_df=input_df)
    assert list(explanation.columns) == ["Feature", "Label", "Value", "Contribution", "Direction"]
    assert len(explanation) == 11
    assert set(explanation["Feature"]) == set(MODEL_FEATURES)
    assert set(explanation["Direction"]).issubset({"Positive", "Negative", "Neutral"})
    assert np.all(np.isfinite(explanation["Value"].to_numpy(dtype=float)))
    assert np.all(np.isfinite(explanation["Contribution"].to_numpy(dtype=float)))

    # Sorted by absolute contribution descending
    abs_contribs = explanation["Contribution"].abs().to_numpy(dtype=float)
    assert np.all(abs_contribs[:-1] >= abs_contribs[1:] - 1e-12)
