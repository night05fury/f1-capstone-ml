"""Unit tests for f1_engine.data dataset and artifact loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import sklearn

from f1_engine.config import MODERN_ERA_START_YEAR
from f1_engine.data import (
    F1DataBundle,
    check_model_version_warning,
    get_finished_status_ids,
    load_model_artifacts,
    load_model_comparison,
)


def test_get_finished_status_ids_includes_lapped_and_excludes_dnfs(
    f1_bundle: F1DataBundle,
) -> None:
    finished_ids = get_finished_status_ids(f1_bundle.status)

    # Classified finish and +1..+9 Laps
    assert 1 in finished_ids
    for sid in range(11, 20):
        assert sid in finished_ids

    # Higher lapped IDs (e.g., 88 = "+10 Laps", 45 = "+11 Laps")
    assert 88 in finished_ids
    assert 45 in finished_ids

    # Mechanical, collision, and disqualification DNFs must be excluded
    for dnf_id in (2, 3, 4, 5, 6, 7, 8, 9, 10, 20):
        assert dnf_id not in finished_ids


def test_load_datasets_modern_era_and_lookup_consistency(
    f1_bundle: F1DataBundle,
) -> None:
    assert isinstance(f1_bundle, F1DataBundle)
    assert f1_bundle.lap_times is None
    assert f1_bundle.pit_stops is None

    for df in (
        f1_bundle.results,
        f1_bundle.races,
        f1_bundle.drivers,
        f1_bundle.constructors,
        f1_bundle.circuits,
        f1_bundle.status,
        f1_bundle.qualifying,
    ):
        assert isinstance(df, pd.DataFrame)
        assert not df.empty

    assert (f1_bundle.races["year"] >= MODERN_ERA_START_YEAR).all()

    # Lookup dicts should be exact inverses and match sorted name lists
    assert len(f1_bundle.driver_name_to_id) == len(f1_bundle.driver_id_to_name)
    for name, did in f1_bundle.driver_name_to_id.items():
        assert f1_bundle.driver_id_to_name[did] == name
    assert f1_bundle.modern_drivers == sorted(f1_bundle.driver_name_to_id.keys())

    assert len(f1_bundle.constructor_name_to_id) == len(f1_bundle.constructor_id_to_name)
    for name, cid in f1_bundle.constructor_name_to_id.items():
        assert f1_bundle.constructor_id_to_name[cid] == name
    assert f1_bundle.modern_constructors == sorted(f1_bundle.constructor_name_to_id.keys())

    assert len(f1_bundle.circuit_name_to_id) == len(f1_bundle.circuit_id_to_name)
    for name, circ_id in f1_bundle.circuit_name_to_id.items():
        assert f1_bundle.circuit_id_to_name[circ_id] == name
    assert f1_bundle.modern_circuits == sorted(f1_bundle.circuit_name_to_id.keys())


def test_check_model_version_warning_matching_and_mismatch() -> None:
    current = sklearn.__version__
    assert check_model_version_warning(None) is None
    assert check_model_version_warning({}) is None
    assert check_model_version_warning({"sklearn_version": current}) is None

    warning_msg = check_model_version_warning({"sklearn_version": "0.0.0-mismatch"})
    assert isinstance(warning_msg, str)
    assert "0.0.0-mismatch" in warning_msg
    assert current in warning_msg


def test_missing_model_artifacts_and_comparison_graceful_fallback(tmp_path: Path) -> None:
    model, features, metadata = load_model_artifacts(
        model_path=tmp_path / "missing_model.pkl",
        features_path=tmp_path / "missing_features.pkl",
        metadata_path=tmp_path / "missing_metadata.json",
    )
    assert model is None
    assert features == []
    assert metadata is None

    comp = load_model_comparison(comparison_path=tmp_path / "missing_comparison.csv")
    assert isinstance(comp, pd.DataFrame)
    assert comp.empty
