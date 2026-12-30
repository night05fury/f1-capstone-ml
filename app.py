"""F1 Race Intelligence Engine — Streamlit Dashboard.

Interactive ML-powered race outcome simulation and modern-era (2010+) Formula 1
historical analytics built on top of the Streamlit-free ``f1_engine`` package.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from f1_engine import (
    FEATURE_NAMES,
    RACES_PER_SEASON,
    F1DataBundle,
    PreRaceFeatureStore,
    build_base_input,
    build_feature_store,
    circuit_records_analysis,
    constructor_analysis,
    constructor_dominance_analysis,
    driver_streaks_analysis,
    driver_trend_analysis,
    explain_prediction,
    generate_simulation_pdf,
    get_actual_dnf_rate,
    head_to_head_comparison,
    load_datasets,
    load_model_artifacts,
    load_model_comparison,
    load_position_model,
    monte_carlo,
    parameter_sensitivity_analysis,
    predict_dnf_probability,
    qualifying_impact_analysis,
    run_grid_simulation,
    strategy_adjustment,
)

# ===================================================
# PAGE CONFIG
# ===================================================

st.set_page_config(
    page_title="F1 Race Intelligence Engine",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===================================================
# F1-THEMED CSS
# ===================================================

st.markdown(
    """
<style>
/* ---- Global Theme ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ---- Header Banner ---- */
.f1-header {
    background: linear-gradient(135deg, #E10600 0%, #1E1E1E 70%);
    padding: 24px 32px;
    border-radius: 12px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(225, 6, 0, 0.25);
}
.f1-header h1 {
    color: white;
    margin: 0;
    font-size: 2.2em;
    font-weight: 700;
    letter-spacing: -0.5px;
}
.f1-header p {
    color: rgba(255, 255, 255, 0.78);
    margin: 4px 0 0 0;
    font-size: 1em;
}

/* ---- Metric Cards ---- */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a1a2e, #16213e);
    border-left: 4px solid #E10600;
    padding: 16px 20px;
    border-radius: 10px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(225, 6, 0, 0.2);
}
div[data-testid="stMetric"] label {
    color: #a0a0b0 !important;
    font-size: 0.8em;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 700;
}

/* ---- Tab Styling ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #0e1117;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 500;
    font-size: 0.85em;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #E10600, #ff2d2d) !important;
    color: white !important;
}

/* ---- Section Headers ---- */
.section-header {
    background: linear-gradient(90deg, #E10600, transparent);
    padding: 2px 0;
    border-radius: 4px;
    margin: 24px 0 12px 0;
}
.section-header h3 {
    color: white;
    padding: 8px 16px;
    margin: 0;
    font-size: 1.1em;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1117, #1a1a2e);
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    color: #E10600;
    font-size: 1.2em;
    border-bottom: 2px solid #E10600;
    padding-bottom: 8px;
}

/* ---- Alerts ---- */
.stAlert {
    border-radius: 8px;
}

/* ---- Download Buttons ---- */
.stDownloadButton button {
    background: linear-gradient(135deg, #E10600, #ff2d2d) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(225, 6, 0, 0.4) !important;
}

/* ---- Dataframe ---- */
.stDataFrame {
    border-radius: 8px;
    overflow: hidden;
}
</style>
""",
    unsafe_allow_html=True,
)

# ===================================================
# HEADER
# ===================================================

st.markdown(
    """
<div class="f1-header">
    <h1>🏎️ Formula 1 Race Intelligence Engine</h1>
    <p>ML-powered race outcome simulation &amp; analytics • Modern Era (2010–present)</p>
</div>
""",
    unsafe_allow_html=True,
)

# ===================================================
# CACHED DATA & MODEL LOADERS
# ===================================================


@st.cache_data(show_spinner="Loading modern-era F1 datasets...")
def get_datasets() -> F1DataBundle:
    """Load modern-era F1 datasets without eager lap_times loading."""
    return load_datasets(include_lap_times=False)


@st.cache_data(show_spinner="Building pre-race feature store...")
def get_feature_store() -> PreRaceFeatureStore:
    """Build O(1) lookup store of real historical pre-race stats for inference."""
    return build_feature_store()


@st.cache_resource(show_spinner="Loading ML model artifacts...")
def get_model_artifacts() -> tuple[Any | None, list[str], dict[str, Any] | None]:
    """Load serialized podium classifier, feature list, and metadata."""
    return load_model_artifacts()


@st.cache_resource(show_spinner="Loading finish-position model...")
def get_position_model() -> Any | None:
    """Load companion finish-position regressor if available."""
    return load_position_model()


@st.cache_data
def get_model_comparison() -> pd.DataFrame:
    """Load model benchmark comparison table."""
    return load_model_comparison()


bundle: F1DataBundle = get_datasets()
feature_store: PreRaceFeatureStore = get_feature_store()
model, feature_cols, model_metadata = get_model_artifacts()
position_model: Any | None = get_position_model()
comparison_df: pd.DataFrame = get_model_comparison()

if model is None:
    st.warning("⚠️ Model artifacts not found. Run `python train.py` to train and export the model.")

# ===================================================
# HELPER FUNCTIONS
# ===================================================


def _default_index(options: list[str], preferred: str, fallback: int = 0) -> int:
    """Return the index of ``preferred`` in ``options`` if present, else ``fallback``."""
    if preferred in options:
        return options.index(preferred)
    return min(fallback, max(len(options) - 1, 0))


def _unwrap_estimator(est: Any) -> Any:
    """Return final step of a Pipeline if applicable, else the estimator itself."""
    return est.steps[-1][1] if hasattr(est, "steps") else est


def _extract_feature_importance(
    trained_model: Any,
    features: list[str],
) -> tuple[pd.DataFrame | None, str]:
    """Safely extract feature importances or linear coefficients from an estimator,
    Pipeline, or CalibratedClassifierCV wrapper.

    Returns:
        ``(importance_df, label_or_estimator_name)``. When ``importance_df`` is
        ``None``, the second element is the estimator class name for UI messaging.
    """
    labels = [FEATURE_NAMES.get(f, f) for f in features]

    # CalibratedClassifierCV: average across calibrated fold estimators
    if hasattr(trained_model, "calibrated_classifiers_"):
        tree_imps: list[np.ndarray] = []
        linear_coefs: list[np.ndarray] = []
        for cal_clf in trained_model.calibrated_classifiers_:
            inner = getattr(cal_clf, "estimator", None)
            if inner is None:
                continue
            leaf = _unwrap_estimator(inner)
            if hasattr(leaf, "feature_importances_"):
                imp = np.asarray(leaf.feature_importances_, dtype=float)
                if len(imp) == len(features):
                    tree_imps.append(imp)
            elif hasattr(leaf, "coef_"):
                coef = np.ravel(np.asarray(leaf.coef_, dtype=float))
                if len(coef) == len(features):
                    linear_coefs.append(coef)

        if tree_imps:
            mean_imp = np.mean(tree_imps, axis=0)
            df = pd.DataFrame({"Feature": labels, "Importance": mean_imp})
            df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
            return df, "Mean Calibrated Feature Importance"

        if linear_coefs:
            mean_coef = np.mean(linear_coefs, axis=0)
            df = pd.DataFrame(
                {
                    "Feature": labels,
                    "Importance": np.abs(mean_coef),
                    "Coefficient": mean_coef,
                    "Direction": np.where(mean_coef >= 0, "Positive", "Negative"),
                }
            )
            df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
            return df, "Mean Calibrated |β|"

    estimator = _unwrap_estimator(trained_model)

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if len(importances) == len(features):
            df = pd.DataFrame({"Feature": labels, "Importance": importances})
            df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
            return df, "Feature Importance"

    if hasattr(estimator, "coef_"):
        coefs = np.ravel(np.asarray(estimator.coef_, dtype=float))
        if len(coefs) == len(features):
            df = pd.DataFrame(
                {
                    "Feature": labels,
                    "Importance": np.abs(coefs),
                    "Coefficient": coefs,
                    "Direction": np.where(coefs >= 0, "Positive", "Negative"),
                }
            )
            df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
            return df, "Absolute Standardized Coefficient |β|"

    return None, type(estimator).__name__


def _format_prerace_stats_df(base_input: dict[str, float]) -> pd.DataFrame:
    """Format the 11 real pre-race ML features into a clean summary DataFrame."""
    rows = [
        ("Starting Grid", f"P{int(round(base_input.get('grid', 1)))}", "Configured qualifying slot"),
        (
            "Qualifying Gap to Pole",
            f"+{base_input.get('qualifying_gap_pct', 0.0):.2f}%",
            "Historical median gap for grid slot",
        ),
        (
            "Driver 5-Race Form",
            f"{base_input.get('driver_rolling_form', 50.0):.1f} / 100",
            "Recent finish score momentum",
        ),
        (
            "Driver 10-Race Podium Rate",
            f"{base_input.get('driver_rolling_podium_rate', 0.0) * 100:.1f}%",
            "Prior 10-race podium share",
        ),
        (
            "Driver Championship Pos",
            f"P{int(round(base_input.get('driver_championship_pos', 10)))}",
            "Latest standing position",
        ),
        (
            "Driver Circuit Podium Rate",
            f"{base_input.get('driver_circuit_podium_rate', 0.0) * 100:.1f}%",
            "Historical podium rate at venue",
        ),
        (
            "Constructor 10-Entry Avg Pts",
            f"{base_input.get('constructor_rolling_points', 0.0):.2f} pts",
            "Recent constructor pace",
        ),
        (
            "Constructor DNF Risk",
            f"{base_input.get('constructor_reliability_risk', 0.0):.1f}%",
            "Recent mechanical/DNF rate",
        ),
        (
            "Team Median Pit Stop",
            f"{base_input.get('team_median_pit_ms', 24000.0) / 1000.0:.2f} s",
            "10-race median pit-lane time",
        ),
        (
            "Constructor Championship Pos",
            f"P{int(round(base_input.get('constructor_championship_pos', 5)))}",
            "Latest team standing",
        ),
        (
            "Constructor Circuit Podium Rate",
            f"{base_input.get('constructor_circuit_podium_rate', 0.0) * 100:.1f}%",
            "Team historical podium rate at venue",
        ),
    ]
    return pd.DataFrame(rows, columns=["Pre-Race Signal", "Value", "Source"])


def _execute_simulation(
    data_bundle: F1DataBundle,
    store: PreRaceFeatureStore,
    trained_model: Any | None,
    pos_model: Any | None,
    features: list[str],
    driver: str,
    constructor: str,
    circuit: str,
    grid: int,
    weather: str,
    tyre: str,
    pit: int,
    form: int,
    risk: int,
    aggro: int,
    pressure: int,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Run decoupled pre-race ML + strategy simulation, Monte Carlo, explainability & sensitivity."""
    driver_id = data_bundle.driver_name_to_id[driver]
    constructor_id = data_bundle.constructor_name_to_id[constructor]
    circuit_id = data_bundle.circuit_name_to_id[circuit]

    base_input = build_base_input(
        driver_id=driver_id,
        constructor_id=constructor_id,
        circuit_id=circuit_id,
        grid=grid,
        feature_store=store,
    )

    grid_table = run_grid_simulation(
        model=trained_model,
        feature_cols=features,
        base_input=base_input,
        weather=weather,
        tyre=tyre,
        pit=pit,
        form=form,
        risk=risk,
        aggro=aggro,
        pressure=pressure,
        position_model=pos_model,
        feature_store=store,
    )

    selected_row = grid_table.loc[grid_table["Grid"] == grid].iloc[0]
    user_base = float(selected_row["Base_Prob"])
    user_prob = float(selected_row["Adjusted_Prob"])
    pos = float(selected_row["Expected_Pos"])
    proj_pts = float(selected_row["Expected_Points"])
    user_delta, effects = strategy_adjustment(
        grid, weather, tyre, pit, form, risk, aggro, pressure
    )

    mc = monte_carlo(user_prob)

    actual_dnf_rate = get_actual_dnf_rate(
        data_bundle.results,
        data_bundle.finished_status_ids,
        constructor_id=constructor_id,
    )
    dnf_prob = predict_dnf_probability(risk, actual_dnf_rate)

    explanation_df = (
        explain_prediction(trained_model, features, pd.DataFrame([base_input]))
        if trained_model is not None and features
        else pd.DataFrame(columns=["Feature", "Label", "Value", "Contribution", "Direction"])
    )

    strategy_params = {
        "Weather": weather,
        "Tyre Strategy": tyre,
        "Pit Crew Rating": f"{pit}/10",
        "Recent Form": f"{form}%",
        "Reliability Risk": f"{risk}%",
        "Aggression": f"{aggro}%",
        "Teammate Pressure": f"{pressure}%",
    }

    pdf_bytes = generate_simulation_pdf(
        driver=driver,
        constructor=constructor,
        circuit=circuit,
        grid=grid,
        podium_prob=user_prob,
        mc_mean=mc["mean"],
        mc_p10=mc["p10"],
        mc_p90=mc["p90"],
        expected_pos=int(round(pos)),
        expected_points=proj_pts,
        dnf_prob=dnf_prob,
        strategy_params=strategy_params,
        grid_table=grid_table,
        base_prob=user_base,
    )

    sim_result: dict[str, Any] = {
        "params": {
            "driver": driver,
            "constructor": constructor,
            "circuit": circuit,
            "grid": grid,
            "weather": weather,
            "tyre": tyre,
            "pit": pit,
            "form": form,
            "risk": risk,
            "aggro": aggro,
            "pressure": pressure,
        },
        "base_input": base_input,
        "explanation_df": explanation_df,
        "has_position_model": pos_model is not None,
        "user_base": user_base,
        "user_delta": user_delta,
        "user_prob": user_prob,
        "expected_pos": pos,
        "expected_points": proj_pts,
        "constructor_pts": proj_pts * 2.0,
        "season_projection_pts": proj_pts * RACES_PER_SEASON,
        "mc": mc,
        "dnf_prob": dnf_prob,
        "effects": effects,
        "grid_table": grid_table,
        "pdf_bytes": pdf_bytes,
    }

    sensitivity_result = parameter_sensitivity_analysis(
        model=trained_model,
        feature_cols=features,
        base_input=base_input,
        weather=weather,
        tyre=tyre,
        pit=pit,
        form=form,
        risk=risk,
        aggro=aggro,
        pressure=pressure,
        feature_store=store,
    )

    return sim_result, sensitivity_result


# ===================================================
# SIDEBAR — RACE PARAMETERS
# ===================================================

driver_list: list[str] = bundle.modern_drivers
constructor_list: list[str] = bundle.modern_constructors
circuit_list: list[str] = bundle.modern_circuits

with st.sidebar:
    st.markdown("## 🏁 Race Parameters")

    driver = st.selectbox(
        "Driver",
        driver_list,
        index=_default_index(driver_list, "Max Verstappen"),
    )
    constructor = st.selectbox(
        "Constructor",
        constructor_list,
        index=_default_index(constructor_list, "Red Bull"),
    )
    circuit = st.selectbox(
        "Circuit",
        circuit_list,
        index=_default_index(circuit_list, "Silverstone Circuit"),
    )

    grid = st.slider("Starting Grid", 1, 20, 1)

    st.markdown("## ⚙️ What-If Race Strategy Layer")
    st.caption(
        "Applied transparently on top of the real historical pre-race ML baseline "
        "(zero double-counting with the ML model)."
    )

    weather = st.selectbox("Weather", ["Dry", "Mixed", "Wet"])
    tyre = st.selectbox("Tyre Strategy", ["Conservative", "Balanced", "Aggressive"], index=1)

    pit = st.slider("Pit Crew Rating", 1, 10, 6)
    form = st.slider("Recent Form", 0, 100, 70)
    risk = st.slider("Reliability Risk", 0, 100, 15)
    aggro = st.slider("Aggression", 0, 100, 60)
    pressure = st.slider("Teammate Pressure", 0, 100, 35)

    st.divider()
    run_prediction = st.button("🏎️ Run Simulation", width="stretch", type="primary")

# Persist simulation & sensitivity results in st.session_state (auto-run once on first load)
if run_prediction or "sim_result" not in st.session_state:
    with st.spinner("Running race simulation & sensitivity sweep..."):
        sim_res, sens_res = _execute_simulation(
            data_bundle=bundle,
            store=feature_store,
            trained_model=model,
            pos_model=position_model,
            features=feature_cols,
            driver=driver,
            constructor=constructor,
            circuit=circuit,
            grid=grid,
            weather=weather,
            tyre=tyre,
            pit=pit,
            form=form,
            risk=risk,
            aggro=aggro,
            pressure=pressure,
        )
        st.session_state["sim_result"] = sim_res
        st.session_state["sensitivity_result"] = sens_res

# ===================================================
# TABS
# ===================================================

tabs = st.tabs(
    [
        "🏁 Race Sim",
        "🧠 Model Brain",
        "🗺️ Circuits",
        "👥 Driver Matchup",
        "🏆 Circuit Records",
        "📈 Driver Trends",
        "🏭 Constructor",
        "🎯 Strategy Lab",
        "🔄 Qualifying",
        "🔥 Streaks",
        "👑 Dominance",
    ]
)

# ===================================================
# TAB 0: RACE SIMULATION
# ===================================================

with tabs[0]:
    sim: dict[str, Any] = st.session_state["sim_result"]
    sim_params = sim["params"]

    current_sidebar_params = {
        "driver": driver,
        "constructor": constructor,
        "circuit": circuit,
        "grid": grid,
        "weather": weather,
        "tyre": tyre,
        "pit": pit,
        "form": form,
        "risk": risk,
        "aggro": aggro,
        "pressure": pressure,
    }
    if current_sidebar_params != sim_params:
        st.info(
            "Sidebar parameters changed — click **Run Simulation** to refresh the results below."
        )

    st.caption(
        f"Active scenario: **{sim_params['driver']}** ({sim_params['constructor']}) • "
        f"**{sim_params['circuit']}** • Starting **P{sim_params['grid']}** • "
        f"{sim_params['weather']} / {sim_params['tyre']} tyres"
    )

    mc = sim["mc"]
    finish_label = (
        "ML Predicted Finish Position" if sim.get("has_position_model") else "Expected Finish"
    )
    finish_value = (
        f"P{sim['expected_pos']:.1f}"
        if sim.get("has_position_model")
        else f"P{int(round(sim['expected_pos']))}"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Real Pre-Race ML Baseline", f"{sim['user_base']:.1f}%")
        st.metric("What-If Strategy Impact", f"{sim['user_delta']:+.1f} pp")
        st.metric(
            "Monte Carlo Podium Rate",
            f"{mc['podium_rate']:.1f}%",
            delta=f"P10 / P50 / P90: {mc['p10']:.1f}% / {mc['p50']:.1f}% / {mc['p90']:.1f}%",
            delta_color="off",
        )

    with col2:
        st.metric(
            "What-If Strategy Adjusted",
            f"{sim['user_prob']:.1f}%",
            delta=f"{sim['user_prob'] - sim['user_base']:+.1f} pp vs ML baseline",
            delta_color="off",
        )
        st.metric(finish_label, finish_value)
        st.metric("DNF Probability", f"{sim['dnf_prob']:.1f}%")

    with col3:
        st.metric("Expected Points", f"{sim['expected_points']:.0f} pts")
        st.metric("Constructor Points (est.)", f"{sim['constructor_pts']:.0f} pts")
        st.metric("Season Projection", f"{sim['season_projection_pts']:.0f} pts")

    # Why this prediction? (Per-prediction explainability + real pre-race stats)
    st.markdown(
        '<div class="section-header"><h3>🔍 Why This Prediction? (Pre-Race Feature Contributions)</h3></div>',
        unsafe_allow_html=True,
    )
    explanation_df: pd.DataFrame = sim.get("explanation_df", pd.DataFrame())
    exp_col1, exp_col2 = st.columns([3, 2])

    with exp_col1:
        if not explanation_df.empty:
            exp_plot = explanation_df.copy()
            exp_chart = (
                alt.Chart(exp_plot)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X(
                        "Contribution:Q",
                        title="Feature Contribution to Podium Odds (+ increases, − decreases)",
                    ),
                    y=alt.Y("Label:N", sort="-x", title=None),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Positive", "Negative", "Neutral"],
                            range=["#00D2BE", "#E10600", "#64748B"],
                        ),
                        legend=alt.Legend(orient="top", title="Direction"),
                    ),
                    tooltip=[
                        alt.Tooltip("Label:N", title="Pre-Race Signal"),
                        alt.Tooltip("Value:Q", title="Feature Value", format=".3f"),
                        alt.Tooltip("Contribution:Q", title="Contribution", format="+.4f"),
                        alt.Tooltip("Direction:N"),
                    ],
                )
                .properties(height=360)
            )
            exp_zero = (
                alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888888").encode(x="x:Q")
            )
            st.altair_chart(exp_chart + exp_zero, width="stretch")
        else:
            st.info("Load a trained model to view per-prediction feature contributions.")

    with exp_col2:
        st.markdown("**Selected Driver & Constructor Pre-Race Stats**")
        prerace_stats_df = _format_prerace_stats_df(sim.get("base_input", {}))
        st.dataframe(prerace_stats_df, width="stretch", hide_index=True, height=340)

    # Strategy breakdown (Altair horizontal bar chart)
    st.markdown(
        '<div class="section-header"><h3>📊 What-If Strategy Impact Breakdown</h3></div>',
        unsafe_allow_html=True,
    )
    effects_df = pd.DataFrame(
        {
            "Factor": list(sim["effects"].keys()),
            "Impact": list(sim["effects"].values()),
        }
    )
    effects_df["Sign"] = np.where(effects_df["Impact"] >= 0, "Positive", "Negative")
    effects_chart = (
        alt.Chart(effects_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Impact:Q", title="Strategy Delta (percentage points)"),
            y=alt.Y("Factor:N", sort="-x", title=None),
            color=alt.Color(
                "Sign:N",
                scale=alt.Scale(domain=["Positive", "Negative"], range=["#00D2BE", "#E10600"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Factor:N"),
                alt.Tooltip("Impact:Q", title="Impact (pp)", format="+.2f"),
            ],
        )
        .properties(height=280)
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888888").encode(x="x:Q")
    st.altair_chart(effects_chart + zero_rule, width="stretch")

    # Grid sensitivity (Altair multi-series line chart with selected grid marker)
    st.markdown(
        '<div class="section-header"><h3>📈 Grid Position Sensitivity (P1 – P20)</h3></div>',
        unsafe_allow_html=True,
    )
    grid_table: pd.DataFrame = sim["grid_table"]
    grid_melted = grid_table.melt(
        id_vars=["Grid", "Expected_Pos", "Expected_Points"],
        value_vars=["Base_Prob", "Adjusted_Prob"],
        var_name="Series",
        value_name="Probability",
    )
    grid_melted["Series"] = grid_melted["Series"].replace(
        {"Base_Prob": "Real Pre-Race ML Baseline", "Adjusted_Prob": "What-If Strategy Adjusted"}
    )

    grid_lines = (
        alt.Chart(grid_melted)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Grid:Q", title="Starting Grid Position", scale=alt.Scale(domain=[1, 20])),
            y=alt.Y("Probability:Q", title="Podium Probability (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Real Pre-Race ML Baseline", "What-If Strategy Adjusted"],
                    range=["#94A3B8", "#E10600"],
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Grid:Q", title="Grid"),
                alt.Tooltip("Series:N"),
                alt.Tooltip("Probability:Q", title="Podium Prob (%)", format=".1f"),
                alt.Tooltip("Expected_Pos:Q", title="Expected Pos", format=".1f"),
                alt.Tooltip("Expected_Points:Q", title="Expected Pts", format=".0f"),
            ],
        )
        .properties(height=340)
    )
    selected_grid_rule = (
        alt.Chart(pd.DataFrame({"Grid": [sim_params["grid"]]}))
        .mark_rule(color="#FFD700", strokeDash=[5, 5], strokeWidth=2)
        .encode(x="Grid:Q")
    )
    st.altair_chart(grid_lines + selected_grid_rule, width="stretch")

    # Download reports (session_state keeps results intact on click)
    report = pd.DataFrame(
        {
            "Driver": [sim_params["driver"]],
            "Constructor": [sim_params["constructor"]],
            "Circuit": [sim_params["circuit"]],
            "Grid": [sim_params["grid"]],
            "ML Prediction (%)": [round(sim["user_base"], 2)],
            "Strategy Impact (pp)": [round(sim["user_delta"], 2)],
            "Final Prediction (%)": [round(sim["user_prob"], 2)],
            "Monte Carlo Mean (%)": [mc["mean"]],
            "Monte Carlo P10 (%)": [mc["p10"]],
            "Monte Carlo P50 (%)": [mc["p50"]],
            "Monte Carlo P90 (%)": [mc["p90"]],
            "Expected Position": [sim["expected_pos"]],
            "Projected Points": [sim["expected_points"]],
            "DNF Probability (%)": [sim["dnf_prob"]],
        }
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "📥 Download Race Report (CSV)",
            report.to_csv(index=False),
            file_name="race_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            "📄 Download Race Report (PDF)",
            sim["pdf_bytes"],
            file_name="race_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

# ===================================================
# TAB 1: MODEL BRAIN
# ===================================================

with tabs[1]:
    st.header("🧠 Model Intelligence & Comparison")

    if model_metadata is not None:
        if model_metadata.get("version_warning"):
            st.warning(f"⚠️ {model_metadata['version_warning']}")

        train_yrs = model_metadata.get("train_years", [])
        test_yrs = model_metadata.get("test_years", [])
        train_span = f"{train_yrs[0]}–{train_yrs[1]}" if len(train_yrs) == 2 else "N/A"
        test_span = f"{test_yrs[0]}–{test_yrs[1]}" if len(test_yrs) == 2 else "N/A"
        meta_metrics = model_metadata.get("metrics", {})

        st.subheader("🏆 Podium Classifier (Calibrated Probability Model)")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Selected Classifier", str(model_metadata.get("model_name", "Unknown")))
        with m2:
            st.metric("scikit-learn Version", str(model_metadata.get("sklearn_version", "Unknown")))
        with m3:
            st.metric(
                "Train Split",
                train_span,
                delta=f"{model_metadata.get('n_train', 0):,} rows",
                delta_color="off",
            )
        with m4:
            st.metric(
                "Test Split",
                test_span,
                delta=f"{model_metadata.get('n_test', 0):,} rows",
                delta_color="off",
            )

        if meta_metrics:
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.metric("ROC-AUC", f"{meta_metrics.get('roc_auc', 0.0):.4f}")
            with k2:
                st.metric("Accuracy", f"{meta_metrics.get('accuracy', 0.0) * 100:.1f}%")
            with k3:
                st.metric("F1 Score", f"{meta_metrics.get('f1_score', 0.0):.4f}")
            with k4:
                st.metric("Log Loss", f"{meta_metrics.get('log_loss', 0.0):.4f}")
            with k5:
                st.metric("Brier Score", f"{meta_metrics.get('brier_score', 0.0):.4f}")

        pos_meta = model_metadata.get("position_model")
        if isinstance(pos_meta, dict):
            st.divider()
            st.subheader("🏁 Finish Position Regressor (Continuous P1–P20 Model)")
            pos_metrics = pos_meta.get("metrics", {})
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                st.metric("Selected Regressor", str(pos_meta.get("model_name", "Unknown")))
            with p2:
                st.metric("MAE (Positions)", f"{pos_metrics.get('mae', 0.0):.3f}")
            with p3:
                st.metric("RMSE (Positions)", f"{pos_metrics.get('rmse', 0.0):.3f}")
            with p4:
                st.metric("R² Score", f"{pos_metrics.get('r2', 0.0):.4f}")

            pos_candidates = pos_meta.get("candidates")
            if isinstance(pos_candidates, list) and pos_candidates:
                pos_comp_df = pd.DataFrame(pos_candidates).rename(
                    columns={
                        "model_name": "Regressor",
                        "mae": "MAE",
                        "rmse": "RMSE",
                        "r2": "R²",
                    }
                )
                st.dataframe(pos_comp_df, width="stretch", hide_index=True)
    else:
        st.info("No `model_metadata.json` found. Run `python train.py` to generate training metadata.")

    st.divider()

    if model is not None and feature_cols:
        imp_df, imp_label = _extract_feature_importance(model, feature_cols)
        if imp_df is not None:
            st.subheader(f"Feature Importance ({imp_label})")
            if "Direction" in imp_df.columns:
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Importance:Q", title=imp_label),
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(
                                domain=["Positive", "Negative"], range=["#00D2BE", "#E10600"]
                            ),
                            legend=alt.Legend(orient="top", title="Effect on Podium Odds"),
                        ),
                        tooltip=[
                            alt.Tooltip("Feature:N"),
                            alt.Tooltip("Coefficient:Q", title="Standardized β", format="+.4f"),
                            alt.Tooltip("Importance:Q", title="|β|", format=".4f"),
                        ],
                    )
                    .properties(height=360)
                )
            else:
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(cornerRadiusEnd=4, color="#E10600")
                    .encode(
                        x=alt.X("Importance:Q", title=imp_label),
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("Feature:N"),
                            alt.Tooltip("Importance:Q", format=".4f"),
                        ],
                    )
                    .properties(height=360)
                )
            st.altair_chart(imp_chart, width="stretch")
        else:
            st.info(
                f"The selected estimator (`{imp_label}`) does not natively expose tree "
                "`feature_importances_` or linear `coef_` attributes (for example, "
                "`HistGradientBoostingClassifier` requires permutation importance)."
            )
    else:
        st.warning("Model not loaded. Cannot display feature importance.")

    st.divider()

    if not comparison_df.empty:
        st.subheader("Model Performance Comparison")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        if {"Model", "ROC AUC"}.issubset(comparison_df.columns):
            best_idx = comparison_df["ROC AUC"].idxmax()
            best_row = comparison_df.loc[best_idx]
            best_model_name = str(best_row["Model"])
            best_auc = float(best_row["ROC AUC"])

            st.subheader("ROC-AUC Comparison")
            comp_plot = comparison_df.copy()
            comp_plot["IsBest"] = np.where(
                comp_plot["Model"] == best_model_name, "Selected Best", "Candidate"
            )
            roc_chart = (
                alt.Chart(comp_plot)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Model:N", sort="-y", title=None),
                    y=alt.Y(
                        "ROC AUC:Q",
                        title="ROC-AUC",
                        scale=alt.Scale(domain=[max(0.0, float(comp_plot["ROC AUC"].min()) - 0.05), 1.0]),
                    ),
                    color=alt.Color(
                        "IsBest:N",
                        scale=alt.Scale(
                            domain=["Selected Best", "Candidate"], range=["#E10600", "#475569"]
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("ROC AUC:Q", format=".4f"),
                        alt.Tooltip("Accuracy:Q", format=".4f"),
                        alt.Tooltip("Log Loss:Q", format=".4f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(roc_chart, width="stretch")

            evaluated_models = ", ".join(comparison_df["Model"].astype(str).tolist())
            st.info(
                f"Evaluated candidates on a chronological holdout split: **{evaluated_models}**. "
                f"**{best_model_name}** achieved the highest ROC-AUC (**{best_auc:.4f}**) and "
                "was selected for race outcome probability estimation."
            )
    else:
        st.warning("Model comparison results not found. Run `python train.py` to generate them.")

# ===================================================
# TAB 2: CIRCUITS MAP
# ===================================================

with tabs[2]:
    st.header("🗺️ F1 Circuit Map")
    st.markdown("Global locations of all modern-era Formula 1 circuits (2010–present).")

    if {"lat", "lng"}.issubset(bundle.circuits.columns):
        st.map(bundle.circuits, latitude="lat", longitude="lng")

        display_cols = [c for c in ["name", "location", "country"] if c in bundle.circuits.columns]
        if display_cols:
            st.subheader("Modern-Era Circuits Directory")
            st.dataframe(
                bundle.circuits[display_cols].sort_values("name").rename(
                    columns={"name": "Circuit", "location": "City", "country": "Country"}
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.warning("Circuit location data not available.")

# ===================================================
# TAB 3: DRIVER MATCHUP
# ===================================================

with tabs[3]:
    st.header("👥 Driver Head-to-Head Comparison")

    col1, col2 = st.columns(2)
    with col1:
        driver1 = st.selectbox(
            "Driver 1",
            driver_list,
            index=_default_index(driver_list, "Lewis Hamilton", fallback=0),
            key="d1",
        )
    with col2:
        driver2 = st.selectbox(
            "Driver 2",
            driver_list,
            index=_default_index(driver_list, "Max Verstappen", fallback=1),
            key="d2",
        )

    if driver1 != driver2:
        driver1_id = bundle.driver_name_to_id.get(driver1)
        driver2_id = bundle.driver_name_to_id.get(driver2)

        if driver1_id is None or driver2_id is None:
            st.error("Could not find selected drivers.")
        else:
            matchup = head_to_head_comparison(bundle, driver1_id, driver2_id)

            if matchup:
                d1_short = driver1.split()[-1]
                d2_short = driver2.split()[-1]
                st.subheader(f"{driver1} vs {driver2}")

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Races Together", matchup["races_together"])
                with c2:
                    st.metric(f"{d1_short} Podiums", matchup["d1_podiums"])
                with c3:
                    st.metric(f"{d2_short} Podiums", matchup["d2_podiums"])
                with c4:
                    st.metric(
                        "Head-to-Head Record",
                        f"{matchup['d1_head_to_head_wins']}–{matchup['d2_head_to_head_wins']}",
                    )

                comparison_data = pd.DataFrame(
                    {
                        "Driver": [driver1, driver2],
                        "Wins": [matchup["d1_wins"], matchup["d2_wins"]],
                        "Podium Rate (%)": [matchup["d1_podium_rate"], matchup["d2_podium_rate"]],
                        "Avg Finish": [
                            round(matchup["d1_avg_finish"], 2),
                            round(matchup["d2_avg_finish"], 2),
                        ],
                        "Total Points": [matchup["d1_points"], matchup["d2_points"]],
                    }
                )
                st.dataframe(comparison_data, width="stretch", hide_index=True)

                timeline: pd.DataFrame | None = matchup.get("timeline")
                if timeline is not None and not timeline.empty:
                    st.markdown(
                        '<div class="section-header"><h3>📈 Race-by-Race Timeline</h3></div>',
                        unsafe_allow_html=True,
                    )

                    tl = timeline.copy()
                    tl["Race_Num"] = np.arange(1, len(tl) + 1)
                    tl["Race_Label"] = tl["year"].astype(str) + " " + tl["name"].astype(str)

                    tcol1, tcol2 = st.columns(2)
                    with tcol1:
                        st.subheader("Cumulative Points")
                        pts_long = tl.melt(
                            id_vars=["Race_Num", "Race_Label"],
                            value_vars=["d1_cum_points", "d2_cum_points"],
                            var_name="DriverKey",
                            value_name="Cumulative Points",
                        )
                        pts_long["Driver"] = pts_long["DriverKey"].replace(
                            {"d1_cum_points": d1_short, "d2_cum_points": d2_short}
                        )
                        pts_chart = (
                            alt.Chart(pts_long)
                            .mark_line(strokeWidth=2.5)
                            .encode(
                                x=alt.X("Race_Num:Q", title="Shared Race #"),
                                y=alt.Y("Cumulative Points:Q", title="Cumulative Points"),
                                color=alt.Color(
                                    "Driver:N",
                                    scale=alt.Scale(
                                        domain=[d1_short, d2_short], range=["#E10600", "#00D2BE"]
                                    ),
                                    legend=alt.Legend(orient="top"),
                                ),
                                tooltip=[
                                    alt.Tooltip("Race_Label:N", title="Grand Prix"),
                                    alt.Tooltip("Driver:N"),
                                    alt.Tooltip("Cumulative Points:Q", format=".1f"),
                                ],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(pts_chart, width="stretch")

                    with tcol2:
                        st.subheader("Finish Position per Race (P1 at Top)")
                        pos_long = tl.melt(
                            id_vars=["Race_Num", "Race_Label"],
                            value_vars=["d1_pos", "d2_pos"],
                            var_name="DriverKey",
                            value_name="Finish Position",
                        )
                        pos_long["Driver"] = pos_long["DriverKey"].replace(
                            {"d1_pos": d1_short, "d2_pos": d2_short}
                        )
                        pos_chart = (
                            alt.Chart(pos_long)
                            .mark_line(point=True, strokeWidth=2)
                            .encode(
                                x=alt.X("Race_Num:Q", title="Shared Race #"),
                                y=alt.Y(
                                    "Finish Position:Q",
                                    title="Finish Position",
                                    scale=alt.Scale(domain=[1, 20], reverse=True),
                                ),
                                color=alt.Color(
                                    "Driver:N",
                                    scale=alt.Scale(
                                        domain=[d1_short, d2_short], range=["#E10600", "#00D2BE"]
                                    ),
                                    legend=alt.Legend(orient="top"),
                                ),
                                tooltip=[
                                    alt.Tooltip("Race_Label:N", title="Grand Prix"),
                                    alt.Tooltip("Driver:N"),
                                    alt.Tooltip("Finish Position:Q", title="Position"),
                                ],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(pos_chart, width="stretch")

                    d1_beat = int(timeline["d1_beat_d2"].sum())
                    total_shared = len(timeline)
                    st.metric(
                        f"{d1_short} Finished Ahead of {d2_short}",
                        f"{d1_beat}/{total_shared} ({d1_beat / total_shared * 100:.1f}%)",
                    )
            else:
                st.warning("These drivers never competed in the same modern-era races.")
    else:
        st.info("Select two different drivers to compare.")

# ===================================================
# TAB 4: CIRCUIT RECORDS
# ===================================================

with tabs[4]:
    st.header("🏆 Circuit Records & Statistics")

    selected_circuit = st.selectbox(
        "Select Circuit",
        circuit_list,
        index=_default_index(circuit_list, "Silverstone Circuit"),
        key="circuit_records",
    )
    circuit_id_rec = bundle.circuit_name_to_id.get(selected_circuit)

    if circuit_id_rec is not None:
        circuit_stats = circuit_records_analysis(bundle, circuit_id_rec)

        if circuit_stats:
            avg_grid_val = circuit_stats["avg_winner_grid"]
            avg_grid_str = f"P{avg_grid_val:.1f}" if avg_grid_val is not None else "N/A"

            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Races Held", circuit_stats["races_held"])
            with c2:
                st.metric("Avg Winner Grid", avg_grid_str)
            with c3:
                st.metric("Historical DNF Rate", f"{circuit_stats['dnf_rate_pct']:.1f}%")
            with c4:
                st.metric(
                    "Top Winner",
                    circuit_stats["top_winners"].index[0]
                    if len(circuit_stats["top_winners"]) > 0
                    else "N/A",
                )
            with c5:
                st.metric(
                    "Top Team",
                    circuit_stats["top_constructors"].index[0]
                    if len(circuit_stats["top_constructors"]) > 0
                    else "N/A",
                )

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Most Wins (Drivers)")
                st.dataframe(
                    circuit_stats["top_winners"].rename_axis("Driver").reset_index(name="Wins"),
                    width="stretch",
                    hide_index=True,
                )
            with col2:
                st.subheader("Most Constructor Wins")
                st.dataframe(
                    circuit_stats["top_constructors"]
                    .rename_axis("Constructor")
                    .reset_index(name="Wins"),
                    width="stretch",
                    hide_index=True,
                )

            st.subheader("Most Podium Finishes (Drivers)")
            st.dataframe(
                circuit_stats["top_podium_drivers"]
                .rename_axis("Driver")
                .reset_index(name="Podiums"),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning("No data available for this circuit.")

# ===================================================
# TAB 5: DRIVER TRENDS
# ===================================================

with tabs[5]:
    st.header("📈 Driver Performance Trends")

    selected_driver = st.selectbox(
        "Select Driver",
        driver_list,
        index=_default_index(driver_list, "Max Verstappen"),
        key="driver_trends",
    )
    driver_id_trend = bundle.driver_name_to_id.get(selected_driver)

    if driver_id_trend is not None:
        trend_data = driver_trend_analysis(bundle, driver_id_trend)

        if trend_data:
            recent_df = trend_data["recent_season"]
            recent_wins = int((recent_df["positionOrder_int"] == 1).sum())
            recent_podiums = int(recent_df["is_podium"].sum())

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Races (2010+)", trend_data["total_races"])
            with c2:
                st.metric("Career Podium Rate", f"{trend_data['podium_rate_pct']:.1f}%")
            with c3:
                st.metric(f"Recent Wins (last {len(recent_df)})", recent_wins)
            with c4:
                st.metric(f"Recent Podiums (last {len(recent_df)})", recent_podiums)

            st.subheader("Performance Trend (Recent Races)")
            trend_plot = recent_df.reset_index(drop=True).copy()
            trend_plot["Race_Idx"] = np.arange(1, len(trend_plot) + 1)

            tc1, tc2 = st.columns(2)
            with tc1:
                avg_pos_chart = (
                    alt.Chart(trend_plot)
                    .mark_line(point=True, color="#E10600", strokeWidth=2.5)
                    .encode(
                        x=alt.X("Race_Idx:Q", title="Recent Race #"),
                        y=alt.Y(
                            "rolling_avg_finish:Q",
                            title="Rolling Avg Finish (P1 at Top)",
                            scale=alt.Scale(domain=[1, 20], reverse=True),
                        ),
                        tooltip=[
                            alt.Tooltip("year:Q", title="Season"),
                            alt.Tooltip("round:Q", title="Round"),
                            alt.Tooltip("rolling_avg_finish:Q", title="Rolling Avg Pos", format=".2f"),
                        ],
                    )
                    .properties(height=280, title="Rolling Average Finish Position")
                )
                st.altair_chart(avg_pos_chart, width="stretch")

            with tc2:
                pod_rate_chart = (
                    alt.Chart(trend_plot)
                    .mark_area(
                        line={"color": "#00D2BE", "strokeWidth": 2.5},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(0, 210, 190, 0.35)", offset=0),
                                alt.GradientStop(color="rgba(0, 210, 190, 0.02)", offset=1),
                            ],
                            x1=1,
                            x2=1,
                            y1=0,
                            y2=1,
                        ),
                    )
                    .encode(
                        x=alt.X("Race_Idx:Q", title="Recent Race #"),
                        y=alt.Y(
                            "rolling_podium_rate:Q",
                            title="Rolling Podium Rate (%)",
                            scale=alt.Scale(domain=[0, 100]),
                        ),
                        tooltip=[
                            alt.Tooltip("year:Q", title="Season"),
                            alt.Tooltip("round:Q", title="Round"),
                            alt.Tooltip(
                                "rolling_podium_rate:Q", title="Rolling Podium %", format=".1f"
                            ),
                            alt.Tooltip("points_per_race:Q", title="Race Points", format=".1f"),
                        ],
                    )
                    .properties(height=280, title="Rolling Podium Rate (%)")
                )
                st.altair_chart(pod_rate_chart, width="stretch")

            st.subheader("Circuit Affinity")
            col1, col2 = st.columns(2)
            affinity_col_config = {
                "Avg Pos": st.column_config.NumberColumn("Avg Pos", format="%.2f"),
                "Podium %": st.column_config.NumberColumn("Podium %", format="%.1f%%"),
            }

            with col1:
                st.write("🏁 Best Circuits")
                st.dataframe(
                    trend_data["best_circuits"][
                        ["name", "avg_position", "podium_rate_pct", "races_count"]
                    ].rename(
                        columns={
                            "name": "Circuit",
                            "avg_position": "Avg Pos",
                            "podium_rate_pct": "Podium %",
                            "races_count": "Races",
                        }
                    ),
                    column_config=affinity_col_config,
                    width="stretch",
                    hide_index=True,
                )
            with col2:
                st.write("🚫 Challenging Circuits")
                st.dataframe(
                    trend_data["worst_circuits"][
                        ["name", "avg_position", "podium_rate_pct", "races_count"]
                    ].rename(
                        columns={
                            "name": "Circuit",
                            "avg_position": "Avg Pos",
                            "podium_rate_pct": "Podium %",
                            "races_count": "Races",
                        }
                    ),
                    column_config=affinity_col_config,
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.warning("No data available for this driver.")

# ===================================================
# TAB 6: CONSTRUCTOR INSIGHTS
# ===================================================

with tabs[6]:
    st.header("🏭 Constructor Performance Analysis")

    selected_constructor = st.selectbox(
        "Select Constructor",
        constructor_list,
        index=_default_index(constructor_list, "Red Bull"),
        key="constructor_analysis",
    )
    constructor_id_analysis = bundle.constructor_name_to_id.get(selected_constructor)

    if constructor_id_analysis is not None:
        const_data = constructor_analysis(bundle, constructor_id_analysis)

        if const_data:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Entries", const_data["total_races"])
            with c2:
                st.metric("Wins", const_data["wins"])
            with c3:
                st.metric("Podiums", const_data["podiums"])
            with c4:
                st.metric("DNF Rate", f"{const_data['dnf_rate']:.1f}%")

            r1, r2 = st.columns(2)
            with r1:
                st.metric("Win Rate", f"{const_data['win_rate']:.1f}%")
            with r2:
                st.metric("Podium Rate", f"{const_data['podium_rate']:.1f}%")

            st.subheader("Recent Points Momentum (10-Entry Rolling Avg)")
            recent_const = const_data["recent_results"].reset_index(drop=True).copy()
            recent_const["Entry_Idx"] = np.arange(1, len(recent_const) + 1)
            const_chart = (
                alt.Chart(recent_const)
                .mark_line(color="#E10600", strokeWidth=2.5)
                .encode(
                    x=alt.X("Entry_Idx:Q", title="Recent Race Entry #"),
                    y=alt.Y("rolling_avg_points:Q", title="Rolling Avg Points / Entry"),
                    tooltip=[
                        alt.Tooltip("year:Q", title="Season"),
                        alt.Tooltip("rolling_avg_points:Q", title="Avg Points", format=".2f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(const_chart, width="stretch")
        else:
            st.warning("No data available for this constructor.")

# ===================================================
# TAB 7: STRATEGY WHAT-IF ANALYSIS
# ===================================================

with tabs[7]:
    st.header("🎯 Strategy Sensitivity Analysis")
    st.markdown(
        """
    This tab sweeps each **What-If Race Strategy Layer** parameter across its full operating
    range while holding all other sidebar settings and the **real historical pre-race ML baseline**
    fixed (zero double-counting).
    """
    )

    sensitivity: dict[str, pd.DataFrame] = st.session_state["sensitivity_result"]
    sim_params_lab = st.session_state["sim_result"]["params"]
    st.caption(
        f"Sensitivity for **{sim_params_lab['driver']}** ({sim_params_lab['constructor']}) at "
        f"**{sim_params_lab['circuit']}** from **P{sim_params_lab['grid']}**"
    )

    param_info: dict[str, dict[str, str]] = {
        "pit": {
            "display": "Pit Crew Rating (1–10)",
            "explanation": (
                "Measures tyre-change speed and consistency. Ratings above 5 improve podium odds; "
                "ratings below 5 penalize pit-lane delta."
            ),
        },
        "form": {
            "display": "Recent Form (0–100%)",
            "explanation": (
                "Captures driver momentum over recent races relative to a 50% baseline."
            ),
        },
        "risk": {
            "display": "Reliability Risk (0–100%)",
            "explanation": (
                "Likelihood of mechanical issues or DNF. Higher reliability risk slopes downward "
                "as mechanical vulnerability erodes podium chances."
            ),
        },
        "aggro": {
            "display": "Aggression (0–100%)",
            "explanation": (
                "Reflects overtaking tendency and on-track risk appetite relative to a 50% baseline."
            ),
        },
        "pressure": {
            "display": "Teammate Pressure (0–100%)",
            "explanation": (
                "Models internal team rivalry intensity — higher pressure generally reduces "
                "projected podium probability."
            ),
        },
    }

    for param, info in param_info.items():
        if param not in sensitivity:
            continue
        st.subheader(f"Impact of {info['display']}")
        st.caption(info["explanation"])

        sens_df = sensitivity[param].copy()
        sens_chart = (
            alt.Chart(sens_df)
            .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), color="#E10600", strokeWidth=2.5)
            .encode(
                x=alt.X("value:Q", title=info["display"]),
                y=alt.Y("podium_prob:Q", title="Podium Probability (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    alt.Tooltip("value:Q", title=info["display"], format=".1f"),
                    alt.Tooltip("podium_prob:Q", title="Podium Prob (%)", format=".2f"),
                    alt.Tooltip("delta:Q", title="Delta vs Baseline (pp)", format="+.2f"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(sens_chart, width="stretch")

    st.divider()
    st.markdown(
        """
    ### 📖 How to Read Sensitivity Curves
    1. **Steepest slopes** identify the highest-leverage parameters for the selected scenario.
    2. **Flat segments** indicate saturation or clipping near 0% / 100% probability bounds.
    3. **Compare scenarios** by changing weather, grid, or circuit in the sidebar and clicking **Run Simulation**.
    """
    )

# ===================================================
# TAB 8: QUALIFYING IMPACT
# ===================================================

with tabs[8]:
    st.header("🔄 Qualifying Position Impact")
    st.markdown("How Saturday qualifying position translates to Sunday race outcomes.")

    if not bundle.qualifying.empty:
        qual_impact, circuit_qual = qualifying_impact_analysis(bundle)

        st.subheader("Average Finish Position by Qualifying Slot")
        qi_plot = qual_impact.reset_index()
        qi_chart = (
            alt.Chart(qi_plot)
            .mark_line(point=True, color="#E10600", strokeWidth=2.5)
            .encode(
                x=alt.X("position:Q", title="Qualifying Position", scale=alt.Scale(domain=[1, 20])),
                y=alt.Y(
                    "avg_finish_pos:Q",
                    title="Average Finish Position (P1 at Top)",
                    scale=alt.Scale(domain=[1, 20], reverse=True),
                ),
                tooltip=[
                    alt.Tooltip("position:Q", title="Qualifying Pos"),
                    alt.Tooltip("avg_finish_pos:Q", title="Avg Finish Pos", format=".2f"),
                    alt.Tooltip("avg_points:Q", title="Avg Points", format=".2f"),
                    alt.Tooltip("races_count:Q", title="Entries"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(qi_chart, width="stretch")

        st.subheader("Qualifying-to-Race Positions Gained by Circuit")
        circuit_display = (
            circuit_qual[["name", "avg_positions_gained", "overtakes_per_race", "entries"]]
            .sort_values("avg_positions_gained", ascending=False)
            .head(20)
            .rename(
                columns={
                    "name": "Circuit",
                    "avg_positions_gained": "Avg Positions Gained",
                    "overtakes_per_race": "Overtakes / Entry",
                    "entries": "Entries",
                }
            )
        )
        st.dataframe(
            circuit_display,
            column_config={
                "Avg Positions Gained": st.column_config.NumberColumn(
                    "Avg Positions Gained", format="%+.2f"
                ),
                "Overtakes / Entry": st.column_config.NumberColumn(
                    "Overtakes / Entry", format="%.2f"
                ),
            },
            width="stretch",
            hide_index=True,
        )

        st.info(
            """
        **Key Insights:**
        - **Positive `Avg Positions Gained`** = drivers typically finish ahead of their qualifying position.
        - **Higher `Overtakes / Entry`** reflects circuits with more forward position recovery during races.
        - Qualifying position remains one of the strongest predictors on tight street circuits.
        """
        )
    else:
        st.warning("Qualifying data not available.")

# ===================================================
# TAB 9: DRIVER STREAKS
# ===================================================

with tabs[9]:
    st.header("🔥 Driver Streaks & Form Analysis")
    st.markdown("Track consecutive achievements, reliability runs, and recent momentum.")

    streak_driver = st.selectbox(
        "Select Driver",
        driver_list,
        index=_default_index(driver_list, "Max Verstappen"),
        key="streak_driver",
    )

    streak_driver_id = bundle.driver_name_to_id.get(streak_driver)
    if streak_driver_id is not None:
        streaks = driver_streaks_analysis(bundle, streak_driver_id)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Longest Podium Streak", streaks["longest_podium_streak"])
        with c2:
            st.metric("Longest Win Streak", streaks["longest_win_streak"])
        with c3:
            st.metric("Current Podium Streak", streaks["current_podium_streak"])
        with c4:
            st.metric("Recent Podiums (Last 10)", streaks["recent_podiums_10"])
        with c5:
            st.metric("Longest DNF Streak", streaks["longest_dnf_streak"])

        if streaks["current_podium_streak"] >= 3:
            st.success(f"🔥 {streak_driver} is on a hot streak ({streaks['current_podium_streak']} consecutive podiums)!")
        elif streaks["current_podium_streak"] == 0:
            st.warning(f"⚠️ {streak_driver} has no active podium streak.")
        else:
            st.info(
                f"📊 {streak_driver} has an active streak of "
                f"{streaks['current_podium_streak']} podium(s)."
            )

        trend_data_streak = driver_trend_analysis(bundle, streak_driver_id)
        if trend_data_streak:
            st.subheader("Last 10 Races — Finishing Position (P1 at Top)")
            recent_10 = trend_data_streak["recent_season"].tail(10).reset_index(drop=True).copy()
            if not recent_10.empty and "positionOrder_int" in recent_10.columns:
                recent_10["Race_Num"] = np.arange(1, len(recent_10) + 1)
                recent_10["Finish_Type"] = np.where(
                    recent_10["positionOrder_int"] == 1,
                    "Win (P1)",
                    np.where(recent_10["is_podium"], "Podium (P2–P3)", "Outside Podium"),
                )

                base_streak = alt.Chart(recent_10).encode(
                    x=alt.X(
                        "Race_Num:O",
                        title="Recent Race (Oldest → Latest)",
                        axis=alt.Axis(labelAngle=0),
                    ),
                    y=alt.Y(
                        "positionOrder_int:Q",
                        title="Finish Position",
                        scale=alt.Scale(domain=[1, 20], reverse=True),
                    ),
                )
                line_layer = base_streak.mark_line(color="#64748B", strokeWidth=2)
                point_layer = base_streak.mark_circle(size=140, opacity=1.0).encode(
                    color=alt.Color(
                        "Finish_Type:N",
                        scale=alt.Scale(
                            domain=["Win (P1)", "Podium (P2–P3)", "Outside Podium"],
                            range=["#FFD700", "#E10600", "#94A3B8"],
                        ),
                        legend=alt.Legend(orient="top", title="Result"),
                    ),
                    tooltip=[
                        alt.Tooltip("Race_Num:O", title="Recent Race #"),
                        alt.Tooltip("year:Q", title="Season"),
                        alt.Tooltip("round:Q", title="Round"),
                        alt.Tooltip("positionOrder_int:Q", title="Finish Position"),
                        alt.Tooltip("Finish_Type:N", title="Outcome"),
                    ],
                )
                podium_cutoff = (
                    alt.Chart(pd.DataFrame({"y": [3.5]}))
                    .mark_rule(color="#FFD700", strokeDash=[4, 4], opacity=0.6)
                    .encode(y="y:Q")
                )
                st.altair_chart(
                    (podium_cutoff + line_layer + point_layer).properties(height=320),
                    width="stretch",
                )

# ===================================================
# TAB 10: CONSTRUCTOR DOMINANCE
# ===================================================

with tabs[10]:
    st.header("👑 Constructor Dominance Index")
    st.markdown("Measure team supremacy across modern-era championship seasons.")

    dom_constructor = st.selectbox(
        "Select Constructor",
        constructor_list,
        index=_default_index(constructor_list, "Mercedes"),
        key="dom_constructor",
    )
    dom_constructor_id = bundle.constructor_name_to_id.get(dom_constructor)

    if dom_constructor_id is not None:
        dom_data = constructor_dominance_analysis(bundle, dom_constructor_id)

        if dom_data:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Wins", dom_data["total_wins"])
            with c2:
                st.metric("Total Podiums", dom_data["total_podiums"])
            with c3:
                st.metric("1-2 Finishes", dom_data["total_one_two"])
            with c4:
                st.metric("Avg Dominance Score", f"{dom_data['avg_dominance_score']:.2f}")

            peak = dom_data["peak_season"]
            if peak is not None:
                st.subheader(f"🏆 Peak Season: {int(peak['year'])}")
                p1, p2, p3 = st.columns(3)
                with p1:
                    st.metric("Wins", int(peak["wins"]))
                with p2:
                    st.metric("Points Share", f"{peak['points_share']:.1f}%")
                with p3:
                    st.metric("Dominance Score", f"{peak['dominance_score']:.2f}")

            seasons_df: pd.DataFrame = dom_data["seasons"]
            if not seasons_df.empty:
                dcol1, dcol2 = st.columns(2)
                with dcol1:
                    st.subheader("Dominance Score by Season")
                    dom_chart = (
                        alt.Chart(seasons_df)
                        .mark_line(point=True, color="#E10600", strokeWidth=2.5)
                        .encode(
                            x=alt.X("year:O", title="Season"),
                            y=alt.Y("dominance_score:Q", title="Dominance Score"),
                            tooltip=[
                                alt.Tooltip("year:O", title="Season"),
                                alt.Tooltip("dominance_score:Q", title="Dominance", format=".2f"),
                                alt.Tooltip("wins:Q", title="Wins"),
                                alt.Tooltip("one_two_finishes:Q", title="1-2 Finishes"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(dom_chart, width="stretch")

                with dcol2:
                    st.subheader("Points Share by Season (%)")
                    share_chart = (
                        alt.Chart(seasons_df)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#00D2BE")
                        .encode(
                            x=alt.X("year:O", title="Season"),
                            y=alt.Y("points_share:Q", title="Points Share (%)"),
                            tooltip=[
                                alt.Tooltip("year:O", title="Season"),
                                alt.Tooltip("points_share:Q", title="Points Share (%)", format=".1f"),
                                alt.Tooltip("points:Q", title="Total Points", format=".1f"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(share_chart, width="stretch")

                st.subheader("Season Breakdown")
                display_dom = seasons_df[
                    ["year", "wins", "podiums", "one_two_finishes", "points_share", "dominance_score"]
                ].rename(
                    columns={
                        "year": "Year",
                        "wins": "Wins",
                        "podiums": "Podiums",
                        "one_two_finishes": "1-2 Finishes",
                        "points_share": "Points Share (%)",
                        "dominance_score": "Dominance Score",
                    }
                )
                st.dataframe(display_dom, width="stretch", hide_index=True)
        else:
            st.warning(f"No dominance data available for {dom_constructor}.")
