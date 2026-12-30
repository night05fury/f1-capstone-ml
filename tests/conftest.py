"""Shared pytest fixtures for the F1 Race Intelligence Engine test suite."""

from __future__ import annotations

import pytest

from f1_engine.data import F1DataBundle, load_datasets
from f1_engine.features import PreRaceFeatureStore, build_feature_store


@pytest.fixture(scope="session")
def f1_bundle() -> F1DataBundle:
    """Load modern-era F1 datasets once per test session without heavy lap_times."""
    return load_datasets(include_lap_times=False)


@pytest.fixture(scope="session")
def feature_store() -> PreRaceFeatureStore:
    """Build the pre-race feature store once per test session."""
    return build_feature_store()

