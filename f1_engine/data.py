"""Pure pandas/pathlib data and model artifact loading for the F1 engine."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from f1_engine.config import (
    COMPARISON_PATH,
    DATASETS_DIR,
    FEATURES_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODERN_ERA_START_YEAR,
    POSITION_MODEL_PATH,
)


@dataclass(frozen=True)
class F1DataBundle:
    """Immutable container for modern-era F1 datasets and O(1) lookup tables."""

    results: pd.DataFrame
    races: pd.DataFrame
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    circuits: pd.DataFrame
    status: pd.DataFrame
    qualifying: pd.DataFrame
    pit_stops: pd.DataFrame | None
    lap_times: pd.DataFrame | None
    finished_status_ids: frozenset[int]
    driver_name_to_id: dict[str, int]
    driver_id_to_name: dict[int, str]
    constructor_name_to_id: dict[str, int]
    constructor_id_to_name: dict[int, str]
    circuit_name_to_id: dict[str, int]
    circuit_id_to_name: dict[int, str]
    modern_drivers: list[str]
    modern_constructors: list[str]
    modern_circuits: list[str]


def get_finished_status_ids(status_df: pd.DataFrame) -> frozenset[int]:
    """Return all statusId values representing a classified finish (including lapped cars).

    Dynamically matches ``status == "Finished"`` or ``"Lap" in status`` so
    ``+1 Lap`` through ``+49 Laps`` are all recognized without hardcoding IDs.
    """
    status_text = status_df["status"].astype(str)
    finished_mask = (status_text == "Finished") | status_text.str.contains("Lap", na=False)
    ids = pd.to_numeric(status_df.loc[finished_mask, "statusId"], errors="coerce").dropna()
    return frozenset(int(sid) for sid in ids)


def load_pit_stops(
    datasets_dir: Path = DATASETS_DIR,
    race_ids: set[int] | frozenset[int] | None = None,
) -> pd.DataFrame:
    """Load ``pit_stops.csv``, optionally filtered to a set of race IDs."""
    pit_stops = pd.read_csv(datasets_dir / "pit_stops.csv")
    if race_ids is not None:
        pit_stops = pit_stops[pit_stops["raceId"].isin(race_ids)].copy()
    return pit_stops


def load_lap_times(
    datasets_dir: Path = DATASETS_DIR,
    race_ids: set[int] | frozenset[int] | None = None,
) -> pd.DataFrame:
    """Load ``lap_times.csv`` with compact dtypes, optionally filtered to ``race_ids``."""
    lap_times = pd.read_csv(
        datasets_dir / "lap_times.csv",
        dtype={"milliseconds": "int32", "lap": "int16", "position": "int16"},
    )
    if race_ids is not None:
        lap_times = lap_times[lap_times["raceId"].isin(race_ids)].copy()
    return lap_times


def load_datasets(
    datasets_dir: Path = DATASETS_DIR,
    start_year: int = MODERN_ERA_START_YEAR,
    include_pit_stops: bool = False,
    include_lap_times: bool = False,
) -> F1DataBundle:
    """Load F1 datasets filtered to the modern era (``year >= start_year``).

    Args:
        datasets_dir: Directory containing the Ergast CSV files.
        start_year: First championship season to include (default: 2010).
        include_pit_stops: Whether to eagerly load ``pit_stops.csv``.
        include_lap_times: Whether to eagerly load ``lap_times.csv`` (17 MB).
            Defaults to ``False`` to keep startup fast.

    Returns:
        An :class:`F1DataBundle` with filtered DataFrames and O(1) lookup dicts.
    """
    base_dir = Path(datasets_dir)

    circuits = pd.read_csv(base_dir / "circuits.csv")
    drivers = pd.read_csv(base_dir / "drivers.csv")
    constructors = pd.read_csv(base_dir / "constructors.csv")
    races = pd.read_csv(base_dir / "races.csv")
    results = pd.read_csv(base_dir / "results.csv")
    qualifying = pd.read_csv(base_dir / "qualifying.csv")
    status = pd.read_csv(base_dir / "status.csv")

    modern_races = races[races["year"] >= start_year].copy()
    race_ids = set(modern_races["raceId"].astype(int))

    modern_results = results[results["raceId"].isin(race_ids)].copy()
    modern_qualifying = qualifying[qualifying["raceId"].isin(race_ids)].copy()

    driver_ids = set(modern_results["driverId"].astype(int))
    constructor_ids = set(modern_results["constructorId"].astype(int))
    circuit_ids = set(modern_races["circuitId"].astype(int))

    drivers_modern = drivers[drivers["driverId"].isin(driver_ids)].copy()
    constructors_modern = constructors[constructors["constructorId"].isin(constructor_ids)].copy()
    circuits_modern = circuits[circuits["circuitId"].isin(circuit_ids)].copy()

    pit_stops_df = load_pit_stops(base_dir, race_ids) if include_pit_stops else None
    lap_times_df = load_lap_times(base_dir, race_ids) if include_lap_times else None

    finished_status_ids = get_finished_status_ids(status)

    driver_full_names = drivers_modern["forename"].astype(str) + " " + drivers_modern["surname"].astype(str)
    driver_name_to_id: dict[str, int] = dict(
        zip(driver_full_names, drivers_modern["driverId"].astype(int), strict=True)
    )
    driver_id_to_name: dict[int, str] = {v: k for k, v in driver_name_to_id.items()}

    constructor_name_to_id: dict[str, int] = dict(
        zip(
            constructors_modern["name"].astype(str),
            constructors_modern["constructorId"].astype(int),
            strict=True,
        )
    )
    constructor_id_to_name: dict[int, str] = {v: k for k, v in constructor_name_to_id.items()}

    circuit_name_to_id: dict[str, int] = dict(
        zip(circuits_modern["name"].astype(str), circuits_modern["circuitId"].astype(int), strict=True)
    )
    circuit_id_to_name: dict[int, str] = {v: k for k, v in circuit_name_to_id.items()}

    return F1DataBundle(
        results=modern_results,
        races=modern_races,
        drivers=drivers_modern,
        constructors=constructors_modern,
        circuits=circuits_modern,
        status=status,
        qualifying=modern_qualifying,
        pit_stops=pit_stops_df,
        lap_times=lap_times_df,
        finished_status_ids=finished_status_ids,
        driver_name_to_id=driver_name_to_id,
        driver_id_to_name=driver_id_to_name,
        constructor_name_to_id=constructor_name_to_id,
        constructor_id_to_name=constructor_id_to_name,
        circuit_name_to_id=circuit_name_to_id,
        circuit_id_to_name=circuit_id_to_name,
        modern_drivers=sorted(driver_name_to_id.keys()),
        modern_constructors=sorted(constructor_name_to_id.keys()),
        modern_circuits=sorted(circuit_name_to_id.keys()),
    )


def check_model_version_warning(metadata: dict[str, Any] | None) -> str | None:
    """Return a warning message if model metadata sklearn_version differs from runtime."""
    if not metadata:
        return None
    trained_version = metadata.get("sklearn_version")
    current_version = sklearn.__version__
    if trained_version and trained_version != current_version:
        return (
            f"Model was trained with scikit-learn {trained_version}, "
            f"but runtime has scikit-learn {current_version}. "
            "Run `python train.py` to retrain under the current environment."
        )
    return None


def load_model_artifacts(
    model_path: Path = MODEL_PATH,
    features_path: Path = FEATURES_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any | None, list[str], dict[str, Any] | None]:
    """Load the serialized ML model, feature list, and optional training metadata.

    If ``metadata["sklearn_version"]`` differs from ``sklearn.__version__``,
    a ``UserWarning`` is emitted and the warning text is attached under
    ``metadata["version_warning"]``.

    Returns:
        ``(model, features, metadata)`` where ``model`` is ``None`` if artifacts
        are missing, ``features`` is a list of feature column names, and
        ``metadata`` is the parsed JSON dict (or ``None`` if not found).
    """
    model_file = Path(model_path)
    features_file = Path(features_path)
    metadata_file = Path(metadata_path)

    if not model_file.exists() or not features_file.exists():
        return None, [], None

    metadata: dict[str, Any] | None = None
    if metadata_file.exists():
        with metadata_file.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    version_warning = check_model_version_warning(metadata)
    if version_warning is not None and metadata is not None:
        metadata["version_warning"] = version_warning
        warnings.warn(version_warning, UserWarning, stacklevel=2)

    model = joblib.load(model_file)
    features = list(joblib.load(features_file))
    return model, features, metadata


def load_model_comparison(comparison_path: Path = COMPARISON_PATH) -> pd.DataFrame:
    """Load ``model_comparison.csv`` if present, else return an empty DataFrame."""
    path = Path(comparison_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_position_model(position_model_path: Path = POSITION_MODEL_PATH) -> Any | None:
    """Load the companion finish-position regressor if present, else return ``None``."""
    path = Path(position_model_path)
    if not path.exists():
        return None
    return joblib.load(path)
