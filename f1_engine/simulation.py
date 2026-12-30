"""Race simulation, strategy adjustment, Monte Carlo, DNF, and sensitivity logic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from f1_engine.config import (
    DEFAULT_DNF_RATE,
    DEFAULT_MONTE_CARLO_RUNS,
    DEFAULT_RANDOM_SEED,
    MODEL_FEATURES,
    POINTS_TABLE,
    TYRE_MAP,
    WEATHER_MAP,
)
from f1_engine.features import (
    DEFAULT_EXPLAIN_BASELINES,
    PIT_MS_MAX,
    PIT_MS_MIN,
    QUAL_GAP_MAX,
    QUAL_GAP_MIN,
    PreRaceFeatureStore,
    build_inference_features,
)

# =========================================
# ENCODING & PROBABILITY HELPERS
# =========================================


def encode_weather(weather: str) -> int:
    """Encode weather condition string (Dry, Mixed, Wet) to integer code."""
    if weather not in WEATHER_MAP:
        raise ValueError(f"Unknown weather {weather!r}. Expected one of {sorted(WEATHER_MAP)}.")
    return WEATHER_MAP[weather]


def encode_tyre(tyre: str) -> int:
    """Encode tyre strategy string (Conservative, Balanced, Aggressive) to integer code."""
    if tyre not in TYRE_MAP:
        raise ValueError(f"Unknown tyre strategy {tyre!r}. Expected one of {sorted(TYRE_MAP)}.")
    return TYRE_MAP[tyre]


def clip_probability_pct(prob_pct: float) -> float:
    """Clip a percentage probability to the closed interval ``[0.0, 100.0]``."""
    return float(min(max(float(prob_pct), 0.0), 100.0))


def ratio_to_pct(prob_ratio: float) -> float:
    """Convert an explicit ``[0.0, 1.0]`` probability ratio to ``[0.0, 100.0]`` percent."""
    return clip_probability_pct(float(prob_ratio) * 100.0)


def official_points_for_position(position: int) -> int:
    """Return championship points for a finishing position under modern F1 rules."""
    return POINTS_TABLE.get(int(position), 0)


def expected_position(prob_pct: float) -> int:
    """Map podium probability percentage (0–100) to expected finishing position."""
    prob = clip_probability_pct(prob_pct)
    if prob >= 90.0:
        return 1
    if prob >= 75.0:
        return 2
    if prob >= 60.0:
        return 3
    if prob >= 45.0:
        return 4
    if prob >= 35.0:
        return 5
    if prob >= 25.0:
        return 7
    if prob >= 15.0:
        return 9
    if prob >= 8.0:
        return 12
    if prob >= 3.0:
        return 15
    return 18


def expected_points(prob_pct: float) -> float:
    """Calculate expected championship points from podium probability percentage (0–100)."""
    return float(official_points_for_position(expected_position(prob_pct)))


# =========================================
# MODEL INPUT & GRID PREDICTION
# =========================================


def build_base_input(
    driver_id: int,
    constructor_id: int,
    circuit_id: int,
    grid: int = 1,
    feature_store: PreRaceFeatureStore | None = None,
    recent_form_override: float | None = None,
    reliability_risk_override: float | None = None,
    pit_crew_rating: float | None = None,
) -> dict[str, float]:
    """Build a single-row 11-feature pre-race vector matching ``MODEL_FEATURES``.

    When ``feature_store`` is provided, populates real historical pre-race stats
    via :func:`f1_engine.features.build_inference_features` with zero coupling to
    post-ML strategy sliders. When ``feature_store`` is ``None``, returns neutral
    pre-race baseline values with ``grid`` and fallback ``qualifying_gap_pct``.
    """
    if feature_store is not None:
        return build_inference_features(
            store=feature_store,
            driver_id=driver_id,
            constructor_id=constructor_id,
            circuit_id=circuit_id,
            grid=grid,
            recent_form_override=recent_form_override,
            reliability_risk_override=reliability_risk_override,
            pit_crew_rating=pit_crew_rating,
        )

    grid_val = 20 if int(grid) == 0 else int(np.clip(int(grid), 1, 20))
    features: dict[str, float] = dict(DEFAULT_EXPLAIN_BASELINES)
    features["grid"] = float(grid_val)
    features["qualifying_gap_pct"] = float(
        np.clip((grid_val - 1) * 0.15, QUAL_GAP_MIN, QUAL_GAP_MAX)
    )
    if recent_form_override is not None:
        features["driver_rolling_form"] = float(np.clip(recent_form_override, 0.0, 100.0))
    if reliability_risk_override is not None:
        features["constructor_reliability_risk"] = float(
            np.clip(reliability_risk_override, 0.0, 100.0)
        )
    if pit_crew_rating is not None:
        base_pit = float(features["team_median_pit_ms"])
        features["team_median_pit_ms"] = float(
            np.clip(base_pit - (float(pit_crew_rating) - 5.0) * 500.0, PIT_MS_MIN, PIT_MS_MAX)
        )
    return {col: float(features[col]) for col in MODEL_FEATURES}


def _build_grid_sweep_frame(
    feature_cols: Sequence[str],
    base_input: dict[str, Any],
    grids: np.ndarray,
    feature_store: PreRaceFeatureStore | None = None,
) -> pd.DataFrame:
    """Build a vectorized feature DataFrame across ``grids``."""
    sim_df = pd.DataFrame([base_input] * len(grids))
    sim_df["grid"] = grids.astype(float)
    if feature_store is not None and "qualifying_gap_pct" in feature_cols:
        fallback_gap = float(base_input.get("qualifying_gap_pct", 1.2))
        sim_df["qualifying_gap_pct"] = [
            float(feature_store.grid_median_qual_gap.get(int(g), fallback_gap)) for g in grids
        ]
    return sim_df.reindex(columns=list(feature_cols), fill_value=0.0)


def predict_grid_probabilities(
    model: Any | None,
    feature_cols: Sequence[str],
    base_input: dict[str, Any],
    grid_positions: Sequence[int] | np.ndarray | None = None,
    feature_store: PreRaceFeatureStore | None = None,
) -> np.ndarray:
    """Predict podium probabilities (0–100%) vectorized across grid positions.

    Args:
        model: Trained scikit-learn classifier with ``predict_proba`` (or ``None``
            for a 50% fallback).
        feature_cols: Ordered list of feature column names expected by ``model``.
        base_input: Base feature dict (``grid`` is overwritten for each position).
        grid_positions: Grid slots to evaluate; defaults to ``1..20``.
        feature_store: Optional :class:`PreRaceFeatureStore`; when provided,
            ``qualifying_gap_pct`` is updated per grid slot from
            ``feature_store.grid_median_qual_gap``.

    Returns:
        1-D ``np.ndarray`` of podium probabilities on the ``0.0..100.0`` scale.
    """
    grids = (
        np.arange(1, 21, dtype=int)
        if grid_positions is None
        else np.asarray(grid_positions, dtype=int)
    )
    if len(grids) == 0:
        return np.array([], dtype=float)

    if model is None:
        return np.full(len(grids), 50.0, dtype=float)

    sim_df = _build_grid_sweep_frame(feature_cols, base_input, grids, feature_store)
    probs = model.predict_proba(sim_df)[:, 1] * 100.0
    return np.clip(probs, 0.0, 100.0).astype(float)


def predict_grid_positions(
    position_model: Any | None,
    feature_cols: Sequence[str],
    base_input: dict[str, Any],
    grid_positions: Sequence[int] | np.ndarray | None = None,
    feature_store: PreRaceFeatureStore | None = None,
) -> np.ndarray:
    """Predict continuous expected finishing positions clipped to ``[1.0, 20.0]``.

    Args:
        position_model: Trained scikit-learn regressor with ``predict`` (or ``None``
            for a grid-identity fallback).
        feature_cols: Ordered list of feature column names expected by ``position_model``.
        base_input: Base feature dict (``grid`` is overwritten for each position).
        grid_positions: Grid slots to evaluate; defaults to ``1..20``.
        feature_store: Optional :class:`PreRaceFeatureStore`; when provided,
            ``qualifying_gap_pct`` is updated per grid slot from
            ``feature_store.grid_median_qual_gap``.

    Returns:
        1-D ``np.ndarray`` of predicted finishing positions in ``[1.0, 20.0]``.
    """
    grids = (
        np.arange(1, 21, dtype=int)
        if grid_positions is None
        else np.asarray(grid_positions, dtype=int)
    )
    if len(grids) == 0:
        return np.array([], dtype=float)

    if position_model is None:
        return np.clip(grids.astype(float), 1.0, 20.0)

    sim_df = _build_grid_sweep_frame(feature_cols, base_input, grids, feature_store)
    preds = np.asarray(position_model.predict(sim_df), dtype=float)
    return np.clip(preds, 1.0, 20.0).astype(float)


# =========================================
# STRATEGY ADJUSTMENTS
# =========================================

_WEATHER_EFFECT: dict[str, float] = {"Dry": 3.0, "Mixed": 0.0, "Wet": -5.0}
_TYRE_EFFECT: dict[str, float] = {"Conservative": -1.5, "Balanced": 1.0, "Aggressive": 3.0}


def strategy_adjustment(
    grid: int,
    weather: str,
    tyre: str,
    pit: int | float,
    form: int | float,
    risk: int | float,
    aggro: int | float,
    pressure: int | float,
) -> tuple[float, dict[str, float]]:
    """Compute rule-based strategy adjustment delta (percentage points) and breakdown."""
    if weather not in _WEATHER_EFFECT:
        raise ValueError(f"Unknown weather {weather!r}.")
    if tyre not in _TYRE_EFFECT:
        raise ValueError(f"Unknown tyre strategy {tyre!r}.")

    effects: dict[str, float] = {
        "Weather": _WEATHER_EFFECT[weather],
        "Tyre": _TYRE_EFFECT[tyre],
        "Pit Crew": (float(pit) - 5.0) * 1.1,
        "Form": (float(form) - 50.0) * 0.2,
        "Reliability": -float(risk) * 0.18,
        "Aggression": (float(aggro) - 50.0) * 0.08,
        "Teammate Pressure": -float(pressure) * 0.07,
    }

    if weather in ("Mixed", "Wet"):
        if grid >= 10:
            effects["Chaos Bonus"] = 2.0
        elif grid <= 3:
            effects["Chaos Bonus"] = -1.0

    return float(sum(effects.values())), effects


def strategy_adjustment_vectorized(
    grids: np.ndarray | Sequence[int],
    weather: str,
    tyre: str,
    pit: int | float,
    form: int | float,
    risk: int | float,
    aggro: int | float,
    pressure: int | float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Vectorized strategy adjustment across multiple grid positions.

    Returns:
        ``(deltas, sample_effects)`` where ``deltas`` is a 1-D float array aligned
        with ``grids`` and ``sample_effects`` is the breakdown dict for ``grids[0]``.
    """
    if weather not in _WEATHER_EFFECT:
        raise ValueError(f"Unknown weather {weather!r}.")
    if tyre not in _TYRE_EFFECT:
        raise ValueError(f"Unknown tyre strategy {tyre!r}.")

    grid_arr = np.asarray(grids, dtype=int)
    base_delta = (
        _WEATHER_EFFECT[weather]
        + _TYRE_EFFECT[tyre]
        + (float(pit) - 5.0) * 1.1
        + (float(form) - 50.0) * 0.2
        + (-float(risk) * 0.18)
        + (float(aggro) - 50.0) * 0.08
        + (-float(pressure) * 0.07)
    )

    deltas = np.full(len(grid_arr), base_delta, dtype=float)
    if weather in ("Mixed", "Wet"):
        deltas[grid_arr >= 10] += 2.0
        deltas[grid_arr <= 3] -= 1.0

    sample_grid = int(grid_arr[0]) if len(grid_arr) > 0 else 1
    _, effects = strategy_adjustment(
        sample_grid, weather, tyre, pit, form, risk, aggro, pressure
    )
    return deltas, effects


def run_grid_simulation(
    model: Any | None,
    feature_cols: Sequence[str],
    base_input: dict[str, Any],
    weather: str,
    tyre: str,
    pit: int | float,
    form: int | float,
    risk: int | float,
    aggro: int | float,
    pressure: int | float,
    grid_positions: Sequence[int] | np.ndarray | None = None,
    position_model: Any | None = None,
    feature_store: PreRaceFeatureStore | None = None,
) -> pd.DataFrame:
    """Run full grid sweep combining real pre-race ML predictions with strategy adjustments.

    When ``position_model`` is provided, ``Expected_Pos`` comes from the ML
    finish-position regressor (rounded to 1 decimal) and ``Expected_Points``
    maps the rounded finishing position via :func:`official_points_for_position`.
    Otherwise falls back to :func:`expected_position` and :func:`expected_points`.

    Returns:
        DataFrame with columns ``Grid``, ``Base_Prob``, ``Adjusted_Prob``,
        ``Expected_Pos``, and ``Expected_Points``.
    """
    grids = (
        np.arange(1, 21, dtype=int)
        if grid_positions is None
        else np.asarray(grid_positions, dtype=int)
    )
    base_probs = predict_grid_probabilities(
        model,
        feature_cols,
        base_input,
        grids,
        feature_store=feature_store,
    )
    deltas, _ = strategy_adjustment_vectorized(
        grids, weather, tyre, pit, form, risk, aggro, pressure
    )
    adjusted_probs = np.clip(base_probs + deltas, 0.0, 100.0)

    if position_model is not None:
        pred_positions = predict_grid_positions(
            position_model,
            feature_cols,
            base_input,
            grids,
            feature_store=feature_store,
        )
        exp_pos: list[float] | np.ndarray = np.round(pred_positions, 1)
        exp_pts = [
            float(official_points_for_position(int(round(float(p))))) for p in pred_positions
        ]
    else:
        exp_pos = [expected_position(float(p)) for p in adjusted_probs]
        exp_pts = [expected_points(float(p)) for p in adjusted_probs]

    return pd.DataFrame(
        {
            "Grid": grids,
            "Base_Prob": np.round(base_probs, 2),
            "Adjusted_Prob": np.round(adjusted_probs, 2),
            "Expected_Pos": exp_pos,
            "Expected_Points": exp_pts,
        }
    )


# =========================================
# MONTE CARLO SIMULATION
# =========================================


def monte_carlo(
    prob_pct: float,
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    seed: int | None = DEFAULT_RANDOM_SEED,
) -> dict[str, float]:
    """Run reproducible Monte Carlo race outcome simulation.

    Args:
        prob_pct: Baseline podium probability percentage (0–100).
        n_simulations: Number of simulated race runs.
        seed: Random seed passed to ``np.random.default_rng``.

    Returns:
        Dict with keys ``podium_rate``, ``mean``, ``std``, ``p10``, ``p50``,
        ``p90``, and ``n_simulations``.
    """
    prob = clip_probability_pct(prob_pct)
    rng = np.random.default_rng(seed)
    sigma = max(prob * 0.10, 1.0)
    noisy_probs = np.clip(rng.normal(prob, sigma, size=n_simulations), 0.0, 100.0)
    outcomes = (rng.random(n_simulations) * 100.0) < noisy_probs

    return {
        "podium_rate": round(float(outcomes.mean() * 100.0), 2),
        "mean": round(float(noisy_probs.mean()), 2),
        "std": round(float(noisy_probs.std()), 2),
        "p10": round(float(np.percentile(noisy_probs, 10)), 2),
        "p50": round(float(np.percentile(noisy_probs, 50)), 2),
        "p90": round(float(np.percentile(noisy_probs, 90)), 2),
        "n_simulations": int(n_simulations),
    }


# =========================================
# DNF PROBABILITY
# =========================================


def get_actual_dnf_rate(
    results_df: pd.DataFrame,
    finished_status_ids: frozenset[int] | set[int],
    driver_id: int | None = None,
    constructor_id: int | None = None,
) -> float:
    """Calculate historical DNF rate (0.0–1.0) from race results and finished status IDs."""
    filtered = results_df
    if driver_id is not None:
        filtered = filtered[filtered["driverId"] == driver_id]
    if constructor_id is not None:
        filtered = filtered[filtered["constructorId"] == constructor_id]

    total = len(filtered)
    if total == 0:
        return DEFAULT_DNF_RATE

    finished = int(filtered["statusId"].isin(finished_status_ids).sum())
    return float((total - finished) / total)


def predict_dnf_probability(
    reliability_risk: int | float,
    constructor_dnf_rate: float = DEFAULT_DNF_RATE,
) -> float:
    """Predict DNF probability percentage (0–100) from reliability risk and historical rate."""
    risk_factor = float(reliability_risk) / 100.0
    adjusted_dnf_pct = float(constructor_dnf_rate) * (1.0 + risk_factor * 0.5) * 100.0
    return round(clip_probability_pct(adjusted_dnf_pct), 2)


# =========================================
# PARAMETER SENSITIVITY ANALYSIS
# =========================================

_SENSITIVITY_RANGES: dict[str, tuple[float, float]] = {
    "pit": (1.0, 10.0),
    "form": (0.0, 100.0),
    "risk": (0.0, 100.0),
    "aggro": (0.0, 100.0),
    "pressure": (0.0, 100.0),
}


def parameter_sensitivity_analysis(
    model: Any | None,
    feature_cols: Sequence[str],
    base_input: dict[str, Any],
    weather: str,
    tyre: str,
    pit: int | float,
    form: int | float,
    risk: int | float,
    aggro: int | float,
    pressure: int | float,
    n_steps: int = 5,
    feature_store: PreRaceFeatureStore | None = None,
) -> dict[str, pd.DataFrame]:
    """Evaluate podium probability sensitivity across the decoupled strategy layer.

    Computes the real pre-race ML baseline once for ``base_input`` (zero
    double-counting with strategy sliders), then sweeps each strategy parameter
    across its operating range through :func:`strategy_adjustment`.

    Returns:
        Mapping of parameter name (``pit``, ``form``, ``risk``, ``aggro``,
        ``pressure``) to a DataFrame with columns ``value``, ``podium_prob``,
        and ``delta`` (change vs. baseline settings).
    """
    grid = int(round(float(base_input.get("grid", 1))))
    current_params: dict[str, float] = {
        "pit": float(pit),
        "form": float(form),
        "risk": float(risk),
        "aggro": float(aggro),
        "pressure": float(pressure),
    }

    ml_base_prob = float(
        predict_grid_probabilities(
            model=model,
            feature_cols=feature_cols,
            base_input=base_input,
            grid_positions=[grid],
            feature_store=feature_store,
        )[0]
    )

    base_strat_delta, _ = strategy_adjustment(
        grid, weather, tyre, pit, form, risk, aggro, pressure
    )
    baseline_prob = clip_probability_pct(ml_base_prob + base_strat_delta)

    sensitivity: dict[str, pd.DataFrame] = {}
    for pname, (low, high) in _SENSITIVITY_RANGES.items():
        values = np.linspace(low, high, n_steps).tolist()
        sweep_probs: list[float] = []
        for val in values:
            p_eval = current_params.copy()
            p_eval[pname] = float(val)
            s_delta, _ = strategy_adjustment(
                grid,
                weather,
                tyre,
                p_eval["pit"],
                p_eval["form"],
                p_eval["risk"],
                p_eval["aggro"],
                p_eval["pressure"],
            )
            sweep_probs.append(clip_probability_pct(ml_base_prob + s_delta))

        prob_arr = np.asarray(sweep_probs, dtype=float)
        sensitivity[pname] = pd.DataFrame(
            {
                "value": [round(float(v), 2) for v in values],
                "podium_prob": np.round(prob_arr, 2),
                "delta": np.round(prob_arr - baseline_prob, 2),
            }
        )

    return sensitivity
