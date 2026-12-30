"""Central configuration and domain constants for the F1 Race Intelligence Engine."""

from __future__ import annotations

from pathlib import Path

# =========================================
# FILESYSTEM PATHS
# =========================================

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
MODEL_PATH: Path = PROJECT_ROOT / "f1_model.pkl"
POSITION_MODEL_PATH: Path = PROJECT_ROOT / "f1_position_model.pkl"
FEATURES_PATH: Path = PROJECT_ROOT / "f1_model_features.pkl"
METADATA_PATH: Path = PROJECT_ROOT / "model_metadata.json"
COMPARISON_PATH: Path = PROJECT_ROOT / "model_comparison.csv"

# =========================================
# ERA & SIMULATION CONSTANTS
# =========================================

MODERN_ERA_START_YEAR: int = 2010
RACES_PER_SEASON: int = 24
DEFAULT_MONTE_CARLO_RUNS: int = 5000
DEFAULT_RANDOM_SEED: int = 42
ROLLING_WINDOW: int = 5
RECENT_RACES: int = 24
RECENT_CONSTRUCTOR_RACES: int = 48
DEFAULT_DNF_RATE: float = 0.15

# =========================================
# F1 POINTS TABLES
# =========================================

POINTS_TABLE: dict[int, int] = {
    1: 25,
    2: 18,
    3: 15,
    4: 12,
    5: 10,
    6: 8,
    7: 6,
    8: 4,
    9: 2,
    10: 1,
}

SPRINT_POINTS_TABLE: dict[int, int] = {
    1: 8,
    2: 7,
    3: 6,
    4: 5,
    5: 4,
    6: 3,
    7: 2,
    8: 1,
}

# =========================================
# FEATURE DEFINITIONS & ENCODINGS
# =========================================

WEATHER_MAP: dict[str, int] = {
    "Dry": 0,
    "Mixed": 1,
    "Wet": 2,
}

TYRE_MAP: dict[str, int] = {
    "Conservative": 0,
    "Balanced": 1,
    "Aggressive": 2,
}

MODEL_FEATURES: list[str] = [
    "grid",
    "qualifying_gap_pct",
    "driver_rolling_form",
    "driver_rolling_podium_rate",
    "constructor_rolling_points",
    "constructor_reliability_risk",
    "team_median_pit_ms",
    "driver_circuit_podium_rate",
    "constructor_circuit_podium_rate",
    "driver_championship_pos",
    "constructor_championship_pos",
]

FEATURE_NAMES: dict[str, str] = {
    "grid": "Starting Grid Position",
    "qualifying_gap_pct": "Qualifying Gap to Pole (%)",
    "driver_rolling_form": "Driver 5-Race Form",
    "driver_rolling_podium_rate": "Driver 10-Race Podium Rate",
    "constructor_rolling_points": "Constructor 10-Entry Avg Points",
    "constructor_reliability_risk": "Constructor DNF Risk (%)",
    "team_median_pit_ms": "Team Median Pit Stop (ms)",
    "driver_circuit_podium_rate": "Driver Circuit Podium Rate",
    "constructor_circuit_podium_rate": "Constructor Circuit Podium Rate",
    "driver_championship_pos": "Driver Championship Position",
    "constructor_championship_pos": "Constructor Championship Position",
}

DNF_CATEGORIES: dict[str, list[str]] = {
    "Mechanical": [
        "Engine",
        "Gearbox",
        "Transmission",
        "Clutch",
        "Hydraulics",
        "Electrical",
        "Brakes",
        "Suspension",
        "Fuel pressure",
        "Oil pressure",
        "Wheel",
        "Throttle",
        "Steering",
        "Turbo",
        "Exhaust",
        "Differential",
        "Overheating",
        "Mechanical",
        "Tyre puncture",
        "Fuel system",
        "Oil leak",
        "Water leak",
        "Fuel leak",
        "Power Unit",
        "ERS",
        "Battery",
        "Energy Store",
        "Control electronics",
        "Heat shield fire",
        "Power loss",
        "Vibrations",
        "Radiator",
        "Water pressure",
        "Undertray",
    ],
    "Collision": [
        "Accident",
        "Collision",
        "Collision damage",
        "Damage",
        "Debris",
        "Puncture",
        "Tyre",
    ],
    "Driver": [
        "Spun off",
        "Driver Seat",
        "Illness",
        "Injury",
        "Seat",
        "Driver unwell",
        "Eye injury",
    ],
    "Other": [
        "Disqualified",
        "Retired",
        "Withdrew",
        "Did not qualify",
        "Not classified",
        "Excluded",
        "107% Rule",
    ],
}
