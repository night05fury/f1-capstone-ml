"""F1 Race Intelligence Engine — Fan-Friendly Streamlit Dashboard.

Clean, decluttered 4-tab Formula 1 weekend predictor and analytics dashboard
built on top of the Streamlit-free ``f1_engine`` package, with live Jolpica-F1
schedules/standings and OpenF1 practice-pace reaction tracking.
"""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from f1_engine import (
    FEATURE_NAMES,
    SCENARIO_PRESETS,
    F1DataBundle,
    PreRaceFeatureStore,
    build_base_input,
    build_fallback_weekend_grid,
    build_feature_store,
    circuit_records_analysis,
    compute_session_reactions,
    constructor_analysis,
    constructor_dominance_analysis,
    driver_streaks_analysis,
    driver_trend_analysis,
    explain_prediction,
    fetch_live_standings,
    fetch_meeting_sessions,
    fetch_openf1_meetings,
    fetch_season_calendar,
    fetch_session_practice_pace,
    generate_simulation_pdf,
    get_actual_dnf_rate,
    get_next_or_latest_race,
    head_to_head_comparison,
    load_datasets,
    load_model_artifacts,
    load_model_comparison,
    load_position_model,
    monte_carlo,
    predict_dnf_probability,
    predict_weekend_grid,
    qualifying_impact_analysis,
    run_grid_simulation,
    strategy_adjustment,
)

# ===================================================
# PAGE CONFIG & MINIMAL DARK F1 THEME
# ===================================================

st.set_page_config(
    page_title="F1 Race Intelligence",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* ---- Top Banner ---- */
.f1-hero {
    background: linear-gradient(125deg, #E10600 0%, #6b0604 38%, #151822 100%);
    padding: 20px 28px;
    border-radius: 14px;
    margin-bottom: 18px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
}
.f1-hero h1 {
    color: #ffffff;
    margin: 0;
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.f1-hero p {
    color: rgba(255, 255, 255, 0.82);
    margin: 4px 0 0 0;
    font-size: 0.95rem;
}

/* ---- Race Weekend Banner ---- */
.weekend-banner {
    background: linear-gradient(145deg, #161b26, #1c2233);
    border-left: 4px solid #E10600;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 8px 0 18px 0;
}
.weekend-title {
    color: #ffffff;
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0 0 4px 0;
}
.weekend-meta {
    color: #a8b0c3;
    font-size: 0.9rem;
    margin: 0 0 12px 0;
}
.session-pill {
    display: inline-block;
    background: rgba(225, 6, 0, 0.16);
    color: #ff6b66;
    border: 1px solid rgba(225, 6, 0, 0.35);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
    margin-top: 4px;
}
.session-pill-muted {
    display: inline-block;
    background: rgba(148, 163, 184, 0.12);
    color: #94a3b8;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.78rem;
    font-weight: 500;
    margin-right: 6px;
    margin-top: 4px;
}

/* ---- Podium Cards ---- */
.podium-card {
    background: linear-gradient(155deg, #171c28, #1f2536);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
    height: 100%;
}
.podium-rank {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}
.podium-driver {
    color: #ffffff;
    font-size: 1.35rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.2;
}
.podium-team {
    font-size: 0.85rem;
    color: #b4bcd0;
    margin: 6px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.team-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.podium-big-stat {
    font-size: 2.0rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.05;
}
.podium-stat-label {
    font-size: 0.75rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.podium-substats {
    display: flex;
    justify-content: space-between;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 0.84rem;
    color: #cbd5e1;
}
.podium-factor {
    margin-top: 10px;
    font-size: 0.82rem;
    color: #94a3b8;
}

/* ---- Reaction Cards ---- */
.reaction-box {
    background: linear-gradient(155deg, #161b26, #1b2232);
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
}
.reaction-box h4 {
    margin: 0 0 10px 0;
    font-size: 1rem;
    font-weight: 700;
    color: #ffffff;
}
.reaction-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
.reaction-row:last-child {
    border-bottom: none;
}
.reaction-name {
    color: #f8fafc;
    font-weight: 600;
    font-size: 0.92rem;
}
.reaction-team {
    color: #94a3b8;
    font-size: 0.78rem;
}
.shift-up {
    color: #22c55e;
    font-weight: 700;
    font-size: 0.92rem;
    text-align: right;
}
.shift-down {
    color: #f87171;
    font-weight: 700;
    font-size: 0.92rem;
    text-align: right;
}
.pos-delta {
    color: #94a3b8;
    font-size: 0.76rem;
    text-align: right;
}

/* ---- Metric Cards ---- */
div[data-testid="stMetric"] {
    background: linear-gradient(150deg, #161b26, #1c2233);
    border-left: 3px solid #E10600;
    padding: 14px 18px;
    border-radius: 10px;
}
div[data-testid="stMetric"] label {
    color: #9aa4b8 !important;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 700;
}

/* ---- Clean Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #121620;
    padding: 6px;
    border-radius: 12px;
    margin-bottom: 12px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 9px 18px;
    font-weight: 600;
    font-size: 0.92rem;
}
.stTabs [aria-selected="true"] {
    background: #E10600 !important;
    color: #ffffff !important;
}

/* ---- Sidebar Status Badge ---- */
.status-badge-live {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(34, 197, 94, 0.14);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.35);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    width: 100%;
    margin-bottom: 10px;
}
.status-badge-offline {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(245, 158, 11, 0.14);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    width: 100%;
    margin-bottom: 10px;
}

/* ---- Info Cards (How It Works) ---- */
.explainer-card {
    background: linear-gradient(155deg, #161b26, #1c2233);
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 14px;
    border-top: 3px solid #E10600;
}
.explainer-card h4 {
    color: #ffffff;
    margin: 0 0 8px 0;
    font-size: 1.08rem;
}
.explainer-card p {
    color: #cbd5e1;
    margin: 0;
    font-size: 0.92rem;
    line-height: 1.6;
}
</style>
""",
    unsafe_allow_html=True,
)


# ===================================================
# CACHED DATA, MODEL & LIVE API LOADERS
# ===================================================


@st.cache_data(show_spinner="Loading modern-era F1 datasets...")
def get_datasets() -> F1DataBundle:
    """Load modern-era F1 datasets without eager lap_times loading."""
    return load_datasets(include_lap_times=False)


@st.cache_data(show_spinner="Building pre-race feature store...")
def get_feature_store() -> PreRaceFeatureStore:
    """Build O(1) lookup store of real historical pre-race stats."""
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


@st.cache_data(ttl=600, show_spinner=False)
def get_season_calendar() -> tuple[int, list[dict[str, Any]]]:
    """Cached Jolpica-F1 season race calendar."""
    try:
        return fetch_season_calendar(timeout=6.0)
    except Exception:
        return 0, []


@st.cache_data(ttl=600, show_spinner=False)
def get_live_standings() -> tuple[dict[str, int], dict[str, int]]:
    """Cached Jolpica-F1 driver and constructor standings."""
    try:
        return fetch_live_standings(timeout=6.0)
    except Exception:
        return {}, {}


@st.cache_data(ttl=600, show_spinner=False)
def get_openf1_meetings() -> tuple[int, list[dict[str, Any]]]:
    """Cached OpenF1 Grand Prix meetings."""
    try:
        return fetch_openf1_meetings(timeout=6.0)
    except Exception:
        return 0, []


@st.cache_data(ttl=600, show_spinner=False)
def get_meeting_sessions(meeting_key: int | str) -> list[dict[str, Any]]:
    """Cached OpenF1 sessions for a specific meeting."""
    try:
        return fetch_meeting_sessions(meeting_key=meeting_key, timeout=6.0)
    except Exception:
        return []


@st.cache_data(ttl=600, show_spinner=False)
def get_session_practice_pace(session_key: int) -> pd.DataFrame:
    """Cached OpenF1 per-driver practice/qualifying pace metrics."""
    try:
        return fetch_session_practice_pace(session_key=session_key, timeout=6.0)
    except Exception:
        return pd.DataFrame()


# ===================================================
# HELPER UTILITIES
# ===================================================


def _default_index(options: list[str], preferred: str, fallback: int = 0) -> int:
    if preferred in options:
        return options.index(preferred)
    return min(fallback, max(len(options) - 1, 0))


def _is_prerace_session(session: dict[str, Any]) -> bool:
    """Return True for Practice / Qualifying sessions (excluding Race / Sprint Race)."""
    name = str(session.get("session_name", "")).lower()
    stype = str(session.get("session_type", "")).lower()
    if "practice" in name or "qualifying" in name or "shootout" in name:
        return True
    return stype in ("practice", "qualifying")


def _short_stage_label(session_name: str) -> str:
    mapping = {
        "Practice 1": "FP1",
        "Practice 2": "FP2",
        "Practice 3": "FP3",
        "Sprint Qualifying": "Sprint Quali",
        "Sprint Shootout": "Sprint Quali",
        "Qualifying": "Qualifying",
    }
    return mapping.get(session_name, session_name)


def _format_date_short(date_str: str) -> str:
    if not date_str:
        return "TBD"
    return str(date_str)[:10]


def _unwrap_estimator(est: Any) -> Any:
    return est.steps[-1][1] if hasattr(est, "steps") else est


def _extract_feature_importance(
    trained_model: Any,
    features: list[str],
) -> tuple[pd.DataFrame | None, str]:
    """Safely extract feature importances or coefficients from calibrated models."""
    labels = [FEATURE_NAMES.get(f, f) for f in features]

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
            df = pd.DataFrame({"Feature": labels, "Importance": np.mean(tree_imps, axis=0)})
            return df.sort_values("Importance", ascending=False).reset_index(drop=True), (
                "Mean Calibrated Feature Importance"
            )
        if linear_coefs:
            mean_coef = np.mean(linear_coefs, axis=0)
            df = pd.DataFrame(
                {
                    "Feature": labels,
                    "Importance": np.abs(mean_coef),
                    "Direction": np.where(mean_coef >= 0, "Positive", "Negative"),
                }
            )
            return df.sort_values("Importance", ascending=False).reset_index(drop=True), (
                "Mean Calibrated |β|"
            )

    estimator = _unwrap_estimator(trained_model)
    if hasattr(estimator, "feature_importances_"):
        imp = np.asarray(estimator.feature_importances_, dtype=float)
        if len(imp) == len(features):
            df = pd.DataFrame({"Feature": labels, "Importance": imp})
            return df.sort_values("Importance", ascending=False).reset_index(drop=True), (
                "Feature Importance"
            )
    if hasattr(estimator, "coef_"):
        coefs = np.ravel(np.asarray(estimator.coef_, dtype=float))
        if len(coefs) == len(features):
            df = pd.DataFrame(
                {
                    "Feature": labels,
                    "Importance": np.abs(coefs),
                    "Direction": np.where(coefs >= 0, "Positive", "Negative"),
                }
            )
            return df.sort_values("Importance", ascending=False).reset_index(drop=True), (
                "Absolute Standardized Coefficient |β|"
            )

    return None, type(estimator).__name__


def _render_podium_cards(pred_df: pd.DataFrame) -> None:
    """Render Gold / Silver / Bronze predicted podium cards for the top 3 drivers."""
    top3 = pred_df.head(3).reset_index(drop=True)
    if top3.empty:
        return

    medals = [
        ("🥇 P1 · Projected Winner", "#FFD700"),
        ("🥈 P2 · Projected 2nd", "#C0C0C0"),
        ("🥉 P3 · Projected 3rd", "#CD7F32"),
    ]
    cols = st.columns(len(top3))
    for idx, row in top3.iterrows():
        medal_label, accent = medals[idx]
        driver_esc = html.escape(str(row["Driver"]))
        team_esc = html.escape(str(row["Team"]))
        team_colour = html.escape(str(row.get("Team_Colour") or "#888888"))
        factor_esc = html.escape(str(row.get("Key_Factor", "")))
        podium_pct = float(row["Podium_Chance_Pct"])
        win_pct = float(row["Win_Chance_Pct"])
        exp_finish = float(row["Predicted_Finish"])

        card_html = f"""
        <div class="podium-card" style="border-top: 4px solid {accent};">
            <div class="podium-rank" style="color: {accent};">{medal_label}</div>
            <div class="podium-driver">{driver_esc}</div>
            <div class="podium-team">
                <span class="team-dot" style="background: {team_colour};"></span>
                <span>{team_esc}</span>
            </div>
            <div class="podium-big-stat">{podium_pct:.1f}%</div>
            <div class="podium-stat-label">Podium Chance</div>
            <div class="podium-substats">
                <span>🏆 Win: <strong>{win_pct:.1f}%</strong></span>
                <span>🏁 Exp. Finish: <strong>P{exp_finish:.1f}</strong></span>
            </div>
            <div class="podium-factor">💡 {factor_esc}</div>
        </div>
        """
        with cols[idx]:
            st.markdown(card_html, unsafe_allow_html=True)


def _render_reaction_card(title: str, rows_df: pd.DataFrame, is_riser: bool) -> None:
    """Render a compact Biggest Risers or Biggest Fallers card."""
    if rows_df.empty:
        body = '<div class="reaction-team">No significant shifts recorded yet.</div>'
    else:
        items: list[str] = []
        for _, r in rows_df.iterrows():
            name = html.escape(str(r["Driver"]))
            team = html.escape(str(r["Team"]))
            shift = float(r["Total_Shift_Pct"])
            pos_shift = int(r["Pos_Shift"])
            shift_cls = "shift-up" if is_riser else "shift-down"
            if pos_shift > 0:
                pos_txt = f"▲ +{pos_shift} pos"
            elif pos_shift < 0:
                pos_txt = f"▼ {pos_shift} pos"
            else:
                pos_txt = "— same pos"
            items.append(
                f"""
                <div class="reaction-row">
                    <div>
                        <div class="reaction-name">{name}</div>
                        <div class="reaction-team">{team}</div>
                    </div>
                    <div>
                        <div class="{shift_cls}">{shift:+.1f}%</div>
                        <div class="pos-delta">{pos_txt}</div>
                    </div>
                </div>
                """
            )
        body = "".join(items)

    border_col = "#22c55e" if is_riser else "#f87171"
    st.markdown(
        f"""
        <div class="reaction-box" style="border-left: 3px solid {border_col};">
            <h4>{title}</h4>
            {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _run_what_if_simulation(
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
) -> dict[str, Any]:
    """Run decoupled pre-race ML prediction + What-If strategy simulation."""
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
    exp_pos = float(selected_row["Expected_Pos"])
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
        expected_pos=int(round(exp_pos)),
        expected_points=proj_pts,
        dnf_prob=dnf_prob,
        strategy_params=strategy_params,
        grid_table=grid_table,
        base_prob=user_base,
    )

    return {
        "user_base": user_base,
        "user_delta": user_delta,
        "user_prob": user_prob,
        "expected_pos": exp_pos,
        "expected_points": proj_pts,
        "mc": mc,
        "dnf_prob": dnf_prob,
        "effects": effects,
        "explanation_df": explanation_df,
        "grid_table": grid_table,
        "pdf_bytes": pdf_bytes,
    }


# ===================================================
# LOAD CORE ARTIFACTS & LIVE CONTEXT
# ===================================================

bundle: F1DataBundle = get_datasets()
feature_store: PreRaceFeatureStore = get_feature_store()
model, feature_cols, model_metadata = get_model_artifacts()
position_model: Any | None = get_position_model()
comparison_df: pd.DataFrame = get_model_comparison()

openf1_year, openf1_meetings = get_openf1_meetings()
cal_year, calendar_races = get_season_calendar()
live_driver_standings, live_constructor_standings = get_live_standings()

# ===================================================
# CLEAN, LIGHTWEIGHT SIDEBAR
# ===================================================

with st.sidebar:
    st.markdown("### 🏎️ F1 Race Intelligence")
    st.caption("Live weekend predictions & historical insights for F1 fans.")

    if openf1_meetings:
        latest_gp = openf1_meetings[0]
        gp_label = html.escape(f"{openf1_year} · {latest_gp['meeting_name']}")
        st.markdown(
            f'<div class="status-badge-live">● Live Data · {gp_label}</div>',
            unsafe_allow_html=True,
        )
    elif calendar_races:
        next_race = get_next_or_latest_race(calendar_races)
        gp_name = next_race["race_name"] if next_race else "Season Loaded"
        gp_label = html.escape(f"{cal_year} · {gp_name}")
        st.markdown(
            f'<div class="status-badge-live">● Schedule Live · {gp_label}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-badge-offline">● Offline Mode · Historical Baseline</div>',
            unsafe_allow_html=True,
        )

    if st.button("🔄 Refresh Live Data", width="stretch"):
        get_season_calendar.clear()
        get_live_standings.clear()
        get_openf1_meetings.clear()
        get_meeting_sessions.clear()
        get_session_practice_pace.clear()
        st.rerun()

    st.divider()
    st.markdown("**Quick Guide**")
    st.markdown(
        "- **Next Race & Practice**: Pick a GP weekend and see how FP1–FP3 & Qualifying shift podium odds.\n"
        "- **What-If Simulator**: Test any driver, team, track, grid slot, and weather scenario in one click.\n"
        "- **Drivers, Teams & Tracks**: Explore head-to-head rivalries, form streaks, and track records."
    )

# ===================================================
# HEADER & 4 FOCUSED TABS
# ===================================================

st.markdown(
    """
<div class="f1-hero">
    <h1>🏎️ Formula 1 Race Intelligence</h1>
    <p>Practice-to-race podium forecasts, live session reactions &amp; interactive what-if strategy</p>
</div>
""",
    unsafe_allow_html=True,
)

if model is None:
    st.warning("⚠️ Model artifacts not found. Run `python train.py` to train and export the models.")

tab_weekend, tab_sim, tab_explore, tab_how = st.tabs(
    [
        "🏁 Next Race & Practice",
        "🎛️ What-If Simulator",
        "🏆 Drivers, Teams & Tracks",
        "🧠 How It Works",
    ]
)

# ===================================================
# TAB 1: NEXT RACE & PRACTICE (DEFAULT HOME)
# ===================================================

with tab_weekend:
    # Build Race Weekend options from OpenF1 -> Jolpica -> Historical fallback
    selected_meeting: dict[str, Any] | None = None
    selected_circuit_name: str = "Silverstone Circuit"
    banner_title: str = "Grand Prix Weekend Forecast"
    banner_meta: str = "Offline baseline · Historical modern-era grid"
    prerace_sessions: list[dict[str, Any]] = []

    if openf1_meetings:
        meeting_labels = [
            f"R{m.get('round', '?')} · {m['meeting_name']} ({m['year']})"
            for m in openf1_meetings
        ]
        sel_col1, sel_col2 = st.columns([3, 1])
        with sel_col1:
            chosen_label = st.selectbox(
                "Grand Prix Weekend",
                meeting_labels,
                index=0,
                key="weekend_gp_select",
            )
        selected_meeting = openf1_meetings[meeting_labels.index(chosen_label)]
        selected_circuit_name = (
            selected_meeting.get("circuit_short_name")
            or selected_meeting.get("location")
            or selected_meeting.get("meeting_name")
            or "Silverstone Circuit"
        )
        banner_title = f"{selected_meeting['year']} {selected_meeting['meeting_name']}"
        banner_meta = (
            f"{selected_meeting.get('circuit_short_name', '')} · "
            f"{selected_meeting.get('location', '')}, {selected_meeting.get('country_name', '')} · "
            f"{_format_date_short(selected_meeting.get('date_start', ''))}"
        )
        all_sessions = get_meeting_sessions(selected_meeting["meeting_key"])
        prerace_sessions = [s for s in all_sessions if _is_prerace_session(s)][:4]
        with sel_col2:
            weather_weekend = st.segmented_control(
                "Expected Race Weather",
                ["Dry", "Mixed", "Wet"],
                default="Dry",
                key="weekend_weather_ctrl",
            )
    elif calendar_races:
        next_race = get_next_or_latest_race(calendar_races)
        race_labels = [
            f"R{r['round']} · {r['race_name']} ({r['season']})" for r in calendar_races
        ]
        default_idx = calendar_races.index(next_race) if next_race in calendar_races else 0
        sel_col1, sel_col2 = st.columns([3, 1])
        with sel_col1:
            chosen_label = st.selectbox(
                "Grand Prix Weekend",
                race_labels,
                index=default_idx,
                key="weekend_cal_select",
            )
        chosen_race = calendar_races[race_labels.index(chosen_label)]
        selected_circuit_name = chosen_race.get("circuit_name") or chosen_race.get("locality") or "Silverstone Circuit"
        banner_title = f"{chosen_race['season']} {chosen_race['race_name']}"
        banner_meta = (
            f"{chosen_race.get('circuit_name', '')} · "
            f"{chosen_race.get('locality', '')}, {chosen_race.get('country', '')} · "
            f"{_format_date_short(chosen_race.get('date', ''))}"
        )
        with sel_col2:
            weather_weekend = st.segmented_control(
                "Expected Race Weather",
                ["Dry", "Mixed", "Wet"],
                default="Dry",
                key="weekend_weather_ctrl",
            )
    else:
        sel_col1, sel_col2 = st.columns([3, 1])
        with sel_col1:
            selected_circuit_name = st.selectbox(
                "Circuit (Offline Baseline)",
                bundle.modern_circuits,
                index=_default_index(bundle.modern_circuits, "Silverstone Circuit"),
                key="weekend_offline_circuit",
            )
        banner_title = f"Race Weekend Forecast — {selected_circuit_name}"
        banner_meta = "Offline Mode · Using latest modern-era grid & pre-race historical stats"
        with sel_col2:
            weather_weekend = st.segmented_control(
                "Expected Race Weather",
                ["Dry", "Mixed", "Wet"],
                default="Dry",
                key="weekend_weather_ctrl",
            )

    if not weather_weekend:
        weather_weekend = "Dry"

    # Build Race Weekend Banner with available session pills
    if prerace_sessions:
        pills_html = "".join(
            f'<span class="session-pill">{html.escape(_short_stage_label(s["session_name"]))}</span>'
            for s in prerace_sessions
        )
    else:
        pills_html = '<span class="session-pill-muted">Pre-Weekend Baseline · No Practice Laps Yet</span>'

    st.markdown(
        f"""
        <div class="weekend-banner">
            <div class="weekend-title">🏁 {html.escape(banner_title)}</div>
            <div class="weekend-meta">{html.escape(banner_meta)}</div>
            <div>{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Pre-weekend baseline pace grid (always available, zero network required)
    baseline_pace_df = build_fallback_weekend_grid(bundle, feature_store, selected_circuit_name)

    # Load cached pace DataFrames for available pre-race sessions
    session_pace_map: dict[str, pd.DataFrame] = {}
    for sess in prerace_sessions:
        s_name = sess["session_name"]
        pace_df = get_session_practice_pace(sess["session_key"])
        if not pace_df.empty:
            session_pace_map[s_name] = pace_df

    # Compact Data Source selector
    source_options: list[str] = ["Pre-Weekend Baseline", *list(session_pace_map.keys()), "✏️ Custom Practice Input"]
    default_source_idx = len(session_pace_map) if session_pace_map else 0
    selected_source = st.segmented_control(
        "Forecast Data Source",
        source_options,
        default=source_options[default_source_idx],
        key="weekend_source_ctrl",
    )
    if not selected_source:
        selected_source = source_options[default_source_idx]

    # Resolve active pace DataFrame
    if selected_source == "Pre-Weekend Baseline":
        active_pace_df = baseline_pace_df
    elif selected_source == "✏️ Custom Practice Input":
        seed_df = (
            list(session_pace_map.values())[-1].copy()
            if session_pace_map
            else baseline_pace_df.copy()
        )
        st.caption(
            "Edit **Practice Rank** or **Pace Gap (%)** below to test hypothetical FP1/FP2/FP3 results before cars hit the track."
        )
        editor_df = seed_df[["driver_name", "team_name", "practice_rank", "gap_to_fastest_pct"]].rename(
            columns={
                "driver_name": "Driver",
                "team_name": "Team",
                "practice_rank": "Practice Rank",
                "gap_to_fastest_pct": "Pace Gap %",
            }
        )
        edited = st.data_editor(
            editor_df,
            width="stretch",
            hide_index=True,
            disabled=["Driver", "Team"],
            column_config={
                "Practice Rank": st.column_config.NumberColumn(
                    "Practice Rank", min_value=1, max_value=22, step=1
                ),
                "Pace Gap %": st.column_config.NumberColumn(
                    "Pace Gap %", min_value=0.0, max_value=10.0, step=0.05, format="%.2f%%"
                ),
            },
            key="custom_practice_editor",
        )
        custom_pace = seed_df.copy()
        custom_pace["practice_rank"] = edited["Practice Rank"].astype(int).values
        custom_pace["gap_to_fastest_pct"] = edited["Pace Gap %"].astype(float).values
        custom_pace["blended_gap_pct"] = custom_pace["gap_to_fastest_pct"]
        active_pace_df = custom_pace
    else:
        active_pace_df = session_pace_map.get(selected_source, baseline_pace_df)

    # Predict weekend grid
    forecast_df = predict_weekend_grid(
        model=model,
        position_model=position_model,
        feature_cols=feature_cols,
        feature_store=feature_store,
        bundle=bundle,
        circuit_name=selected_circuit_name,
        session_pace_df=active_pace_df,
        weather=weather_weekend,
        tyre="Balanced",
        live_driver_standings=live_driver_standings or None,
        live_constructor_standings=live_constructor_standings or None,
    )

    if not forecast_df.empty:
        st.markdown("#### 🏆 Predicted Podium")
        _render_podium_cards(forecast_df)

        st.markdown("#### 📋 Full Grid Forecast")
        display_grid = forecast_df[
            [
                "Projected_Pos",
                "Driver",
                "Team",
                "Practice_Rank",
                "Gap_Pct",
                "Podium_Chance_Pct",
                "Win_Chance_Pct",
                "Predicted_Finish",
                "Key_Factor",
            ]
        ].rename(
            columns={
                "Projected_Pos": "Pos",
                "Practice_Rank": "Practice Rank",
                "Gap_Pct": "Pace Gap %",
                "Podium_Chance_Pct": "Podium Chance",
                "Win_Chance_Pct": "Win Chance",
                "Predicted_Finish": "Expected Finish",
                "Key_Factor": "Key Factor",
            }
        )
        st.dataframe(
            display_grid,
            width="stretch",
            hide_index=True,
            column_config={
                "Pos": st.column_config.NumberColumn("Pos", format="P%d"),
                "Practice Rank": st.column_config.NumberColumn("Practice Rank", format="P%d"),
                "Pace Gap %": st.column_config.NumberColumn("Pace Gap %", format="+%.2f%%"),
                "Podium Chance": st.column_config.ProgressColumn(
                    "Podium Chance", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "Win Chance": st.column_config.ProgressColumn(
                    "Win Chance", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "Expected Finish": st.column_config.NumberColumn("Expected Finish", format="P%.1f"),
            },
        )
    else:
        st.info("No grid data available for this selection yet.")

    # ---- Session-by-Session Reactions ----
    st.divider()
    st.markdown("#### 📈 Session-by-Session Reactions — How Practice Changed the Odds")

    stage_predictions: dict[str, pd.DataFrame] = {}
    if not baseline_pace_df.empty:
        stage_predictions["Pre-Weekend"] = predict_weekend_grid(
            model=model,
            position_model=position_model,
            feature_cols=feature_cols,
            feature_store=feature_store,
            bundle=bundle,
            circuit_name=selected_circuit_name,
            session_pace_df=baseline_pace_df,
            weather=weather_weekend,
            tyre="Balanced",
            live_driver_standings=live_driver_standings or None,
            live_constructor_standings=live_constructor_standings or None,
        )

    for s_name, s_pace in session_pace_map.items():
        stage_predictions[_short_stage_label(s_name)] = predict_weekend_grid(
            model=model,
            position_model=position_model,
            feature_cols=feature_cols,
            feature_store=feature_store,
            bundle=bundle,
            circuit_name=selected_circuit_name,
            session_pace_df=s_pace,
            weather=weather_weekend,
            tyre="Balanced",
            live_driver_standings=live_driver_standings or None,
            live_constructor_standings=live_constructor_standings or None,
        )

    if len(stage_predictions) >= 2:
        summary_df, history_long_df = compute_session_reactions(stage_predictions)

        risers_df = (
            summary_df[summary_df["Total_Shift_Pct"] > 0]
            .sort_values(["Total_Shift_Pct", "Pos_Shift"], ascending=[False, False])
            .head(3)
        )
        fallers_df = (
            summary_df[summary_df["Total_Shift_Pct"] < 0]
            .sort_values(["Total_Shift_Pct", "Pos_Shift"], ascending=[True, True])
            .head(3)
        )

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            _render_reaction_card("🔥 Biggest Risers", risers_df, is_riser=True)
        with r_col2:
            _render_reaction_card("❄️ Biggest Fallers", fallers_df, is_riser=False)

        # Weekend Momentum Chart for Top 6 contenders
        top6_drivers = summary_df.head(6)["Driver"].tolist()
        momentum_df = history_long_df[history_long_df["Driver"].isin(top6_drivers)].copy()
        stage_order = list(stage_predictions.keys())

        if not momentum_df.empty:
            st.markdown("##### Top 6 Contenders — Podium Chance Across the Weekend")
            momentum_chart = (
                alt.Chart(momentum_df)
                .mark_line(point=alt.OverlayMarkDef(filled=True, size=70), strokeWidth=2.6)
                .encode(
                    x=alt.X("Stage:N", sort=stage_order, title=None),
                    y=alt.Y(
                        "Podium_Chance_Pct:Q",
                        title="Podium Chance (%)",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    color=alt.Color(
                        "Driver:N",
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Driver:N"),
                        alt.Tooltip("Team:N"),
                        alt.Tooltip("Stage:N"),
                        alt.Tooltip("Podium_Chance_Pct:Q", title="Podium %", format=".1f"),
                        alt.Tooltip("Predicted_Finish:Q", title="Exp. Finish", format=".1f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(momentum_chart, width="stretch")
    else:
        st.caption(
            "Session-by-session odds tracking activates automatically once FP1, FP2, FP3, or Qualifying laps are available for the selected weekend."
        )


# ===================================================
# TAB 2: WHAT-IF SIMULATOR
# ===================================================

with tab_sim:
    st.markdown("#### 🎛️ Test Any Race Scenario")
    st.caption(
        "Pick a driver, team, circuit, and starting grid — then click a race preset to see how the odds shift."
    )

    c1, c2, c3, c4 = st.columns([2, 2, 2, 1.3])
    with c1:
        sim_driver = st.selectbox(
            "Driver",
            bundle.modern_drivers,
            index=_default_index(bundle.modern_drivers, "Max Verstappen"),
            key="sim_driver",
        )
    with c2:
        sim_team = st.selectbox(
            "Team",
            bundle.modern_constructors,
            index=_default_index(bundle.modern_constructors, "Red Bull"),
            key="sim_team",
        )
    with c3:
        sim_circuit = st.selectbox(
            "Circuit",
            bundle.modern_circuits,
            index=_default_index(bundle.modern_circuits, "Silverstone Circuit"),
            key="sim_circuit",
        )
    with c4:
        sim_grid = st.slider("Starting Grid", 1, 20, 1, key="sim_grid")

    preset_names = list(SCENARIO_PRESETS.keys())
    selected_preset = st.segmented_control(
        "One-Click Race Scenario",
        preset_names,
        default=preset_names[0],
        key="sim_preset_ctrl",
    )
    if not selected_preset:
        selected_preset = preset_names[0]

    preset_cfg = SCENARIO_PRESETS[selected_preset]
    st.caption(f"**{selected_preset}:** {preset_cfg['description']}")

    # Sync advanced slider defaults whenever the user switches presets
    if st.session_state.get("_last_sim_preset") != selected_preset:
        st.session_state["_last_sim_preset"] = selected_preset
        st.session_state["adv_weather"] = preset_cfg["weather"]
        st.session_state["adv_tyre"] = preset_cfg["tyre"]
        st.session_state["adv_pit"] = int(preset_cfg["pit"])
        st.session_state["adv_form"] = int(preset_cfg["form"])
        st.session_state["adv_risk"] = int(preset_cfg["risk"])
        st.session_state["adv_aggro"] = int(preset_cfg["aggro"])
        st.session_state["adv_pressure"] = int(preset_cfg["pressure"])

    with st.expander("⚙️ Advanced Strategy Sliders (Optional)", expanded=False):
        a1, a2, a3 = st.columns(3)
        with a1:
            sim_weather = st.selectbox("Weather", ["Dry", "Mixed", "Wet"], key="adv_weather")
            sim_tyre = st.selectbox(
                "Tyre Strategy", ["Conservative", "Balanced", "Aggressive"], key="adv_tyre"
            )
        with a2:
            sim_pit = st.slider("Pit Crew Rating", 1, 10, key="adv_pit")
            sim_form = st.slider("Recent Form", 0, 100, key="adv_form")
            sim_risk = st.slider("Reliability Risk", 0, 100, key="adv_risk")
        with a3:
            sim_aggro = st.slider("Aggression", 0, 100, key="adv_aggro")
            sim_pressure = st.slider("Teammate Pressure", 0, 100, key="adv_pressure")

    sim_key = (
        sim_driver,
        sim_team,
        sim_circuit,
        sim_grid,
        sim_weather,
        sim_tyre,
        sim_pit,
        sim_form,
        sim_risk,
        sim_aggro,
        sim_pressure,
    )
    if st.session_state.get("what_if_key") != sim_key or "what_if_result" not in st.session_state:
        st.session_state["what_if_result"] = _run_what_if_simulation(
            data_bundle=bundle,
            store=feature_store,
            trained_model=model,
            pos_model=position_model,
            features=feature_cols,
            driver=sim_driver,
            constructor=sim_team,
            circuit=sim_circuit,
            grid=sim_grid,
            weather=sim_weather,
            tyre=sim_tyre,
            pit=sim_pit,
            form=sim_form,
            risk=sim_risk,
            aggro=sim_aggro,
            pressure=sim_pressure,
        )
        st.session_state["what_if_key"] = sim_key

    sim = st.session_state["what_if_result"]
    mc = sim["mc"]

    # 4 plain-English KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Podium Chance",
            f"{sim['user_prob']:.1f}%",
            delta=f"{sim['user_delta']:+.1f}% from strategy (Base {sim['user_base']:.1f}%)",
            delta_color="off",
        )
    with k2:
        st.metric(
            "Expected Finish",
            f"P{sim['expected_pos']:.1f}",
            delta=f"Range: P{max(1, int(round(sim['expected_pos'] - 2)))}–P{min(20, int(round(sim['expected_pos'] + 2)))}",
            delta_color="off",
        )
    with k3:
        st.metric(
            "Expected Points",
            f"{sim['expected_points']:.0f} pts",
            delta=f"Monte Carlo P50: {mc['p50']:.1f}%",
            delta_color="off",
        )
    with k4:
        st.metric(
            "Retirement (DNF) Risk",
            f"{sim['dnf_prob']:.1f}%",
            delta=f"{sim_weather} · {sim_tyre} tyres",
            delta_color="off",
        )

    # Charts side-by-side: Explainability + Grid Position Curve
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("##### 🔍 What's helping vs. hurting this driver?")
        exp_df: pd.DataFrame = sim["explanation_df"]
        if not exp_df.empty:
            exp_chart = (
                alt.Chart(exp_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Contribution:Q", title="Impact on Podium Odds"),
                    y=alt.Y("Label:N", sort="-x", title=None),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Positive", "Negative", "Neutral"],
                            range=["#22c55e", "#E10600", "#64748B"],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Label:N", title="Factor"),
                        alt.Tooltip("Value:Q", title="Value", format=".2f"),
                        alt.Tooltip("Contribution:Q", title="Impact", format="+.4f"),
                    ],
                )
                .properties(height=340)
            )
            zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#64748b").encode(x="x:Q")
            st.altair_chart(exp_chart + zero_line, width="stretch")
        else:
            st.info("Train or load a model to view per-driver signal contributions.")

    with ch2:
        st.markdown("##### 📈 Grid Position Curve (P1–P20)")
        grid_tbl: pd.DataFrame = sim["grid_table"]
        curve_long = grid_tbl.melt(
            id_vars=["Grid"],
            value_vars=["Adjusted_Prob", "Base_Prob"],
            var_name="Curve",
            value_name="Podium_Pct",
        )
        curve_long["Curve"] = curve_long["Curve"].replace(
            {"Adjusted_Prob": "With Race Scenario", "Base_Prob": "Pure ML Baseline"}
        )
        curve_chart = (
            alt.Chart(curve_long)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("Grid:Q", title="Starting Grid Position", scale=alt.Scale(domain=[1, 20])),
                y=alt.Y("Podium_Pct:Q", title="Podium Chance (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Curve:N",
                    scale=alt.Scale(
                        domain=["With Race Scenario", "Pure ML Baseline"],
                        range=["#E10600", "#94a3b8"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Grid:Q", title="Start Grid"),
                    alt.Tooltip("Curve:N"),
                    alt.Tooltip("Podium_Pct:Q", title="Podium %", format=".1f"),
                ],
            )
            .properties(height=340)
        )
        selected_rule = (
            alt.Chart(pd.DataFrame({"Grid": [sim_grid]}))
            .mark_rule(color="#FFD700", strokeDash=[4, 4], strokeWidth=2)
            .encode(x="Grid:Q")
        )
        st.altair_chart(curve_chart + selected_rule, width="stretch")

    # Export buttons
    report_csv = pd.DataFrame(
        {
            "Driver": [sim_driver],
            "Team": [sim_team],
            "Circuit": [sim_circuit],
            "Starting_Grid": [sim_grid],
            "Scenario": [selected_preset],
            "ML_Baseline_Podium_Pct": [sim["user_base"]],
            "Scenario_Podium_Pct": [sim["user_prob"]],
            "Expected_Finish": [sim["expected_pos"]],
            "Expected_Points": [sim["expected_points"]],
            "DNF_Risk_Pct": [sim["dnf_prob"]],
        }
    ).to_csv(index=False)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 Download Simulation (CSV)",
            report_csv,
            file_name="f1_what_if_simulation.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "📄 Download Race Report (PDF)",
            sim["pdf_bytes"],
            file_name="f1_what_if_report.pdf",
            mime="application/pdf",
            width="stretch",
        )


# ===================================================
# TAB 3: DRIVERS, TEAMS & TRACKS
# ===================================================

with tab_explore:
    view_mode = st.segmented_control(
        "Explore Modern-Era History (2010–Present)",
        [
            "Driver vs Driver",
            "Driver Form & Streaks",
            "Team Strength",
            "Track Records & Overtaking",
        ],
        default="Driver vs Driver",
        key="explore_view_ctrl",
    )
    if not view_mode:
        view_mode = "Driver vs Driver"

    # ---- 1. Driver vs Driver ----
    if view_mode == "Driver vs Driver":
        d1_col, d2_col = st.columns(2)
        with d1_col:
            h2h_d1 = st.selectbox(
                "Driver 1",
                bundle.modern_drivers,
                index=_default_index(bundle.modern_drivers, "Max Verstappen"),
                key="h2h_d1",
            )
        with d2_col:
            h2h_d2 = st.selectbox(
                "Driver 2",
                bundle.modern_drivers,
                index=_default_index(bundle.modern_drivers, "Lewis Hamilton", fallback=1),
                key="h2h_d2",
            )

        if h2h_d1 == h2h_d2:
            st.info("Pick two different drivers to compare their head-to-head record.")
        else:
            h2h = head_to_head_comparison(
                bundle,
                bundle.driver_name_to_id[h2h_d1],
                bundle.driver_name_to_id[h2h_d2],
            )
            if h2h is None:
                st.info(f"{h2h_d1} and {h2h_d2} haven't raced in the same Grand Prix in the modern era.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Shared Races", f"{h2h['races_together']}")
                with m2:
                    st.metric(
                        "Head-to-Head Finishes",
                        f"{h2h['d1_head_to_head_wins']} – {h2h['d2_head_to_head_wins']}",
                        delta=f"{h2h_d1.split()[-1]} vs {h2h_d2.split()[-1]}",
                        delta_color="off",
                    )
                with m3:
                    st.metric(
                        "Podiums Together",
                        f"{h2h['d1_podiums']} – {h2h['d2_podiums']}",
                        delta=f"{h2h['d1_podium_rate']:.0f}% vs {h2h['d2_podium_rate']:.0f}%",
                        delta_color="off",
                    )
                with m4:
                    st.metric(
                        "Total Points",
                        f"{h2h['d1_points']:.0f} – {h2h['d2_points']:.0f}",
                        delta=f"Avg finish P{h2h['d1_avg_finish']:.1f} vs P{h2h['d2_avg_finish']:.1f}",
                        delta_color="off",
                    )

                tl = h2h["timeline"].copy()
                tl["Race #"] = np.arange(1, len(tl) + 1)
                pts_long = tl.melt(
                    id_vars=["Race #", "year", "name"],
                    value_vars=["d1_cum_points", "d2_cum_points"],
                    var_name="Driver",
                    value_name="Cumulative Points",
                )
                pts_long["Driver"] = pts_long["Driver"].replace(
                    {"d1_cum_points": h2h_d1, "d2_cum_points": h2h_d2}
                )
                st.markdown("##### Cumulative Points in Shared Races")
                pts_chart = (
                    alt.Chart(pts_long)
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x=alt.X("Race #:Q", title="Shared Race Number"),
                        y=alt.Y("Cumulative Points:Q", title="Cumulative Points"),
                        color=alt.Color(
                            "Driver:N",
                            scale=alt.Scale(range=["#E10600", "#00D2BE"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Driver:N"),
                            alt.Tooltip("year:O", title="Season"),
                            alt.Tooltip("name:N", title="Grand Prix"),
                            alt.Tooltip("Cumulative Points:Q", format=".0f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(pts_chart, width="stretch")

    # ---- 2. Driver Form & Streaks ----
    elif view_mode == "Driver Form & Streaks":
        trend_driver = st.selectbox(
            "Select Driver",
            bundle.modern_drivers,
            index=_default_index(bundle.modern_drivers, "Max Verstappen"),
            key="trend_driver_select",
        )
        did = bundle.driver_name_to_id[trend_driver]
        trend = driver_trend_analysis(bundle, did)
        streaks = driver_streaks_analysis(bundle, did)

        if trend is None:
            st.info("No modern-era race results available for this driver.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("Career Podium Rate", f"{trend['podium_rate_pct']:.1f}%", delta=f"{trend['total_races']} races", delta_color="off")
            with k2:
                st.metric("Longest Podium Streak", f"{streaks['longest_podium_streak']} races")
            with k3:
                st.metric("Longest Win Streak", f"{streaks['longest_win_streak']} races")
            with k4:
                st.metric("Recent Podiums (Last 10)", f"{streaks['recent_podiums_10']} / 10")

            recent_df = trend["recent_season"].copy()
            recent_df["Race #"] = np.arange(1, len(recent_df) + 1)
            st.markdown("##### Recent Rolling Finish Position (Higher = Better)")
            form_chart = (
                alt.Chart(recent_df)
                .mark_line(point=True, color="#E10600", strokeWidth=2.5)
                .encode(
                    x=alt.X("Race #:Q", title="Recent Races"),
                    y=alt.Y(
                        "rolling_avg_finish:Q",
                        title="5-Race Rolling Avg Finish",
                        scale=alt.Scale(reverse=True, domain=[1, 20]),
                    ),
                    tooltip=[
                        alt.Tooltip("year:O", title="Season"),
                        alt.Tooltip("positionOrder_int:Q", title="Finish Pos"),
                        alt.Tooltip("rolling_avg_finish:Q", title="5-Race Avg", format=".2f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(form_chart, width="stretch")

            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("##### ⭐ Best Circuits")
                st.dataframe(
                    trend["best_circuits"][["name", "avg_position", "podium_rate_pct", "races_count"]].rename(
                        columns={
                            "name": "Circuit",
                            "avg_position": "Avg Finish",
                            "podium_rate_pct": "Podium %",
                            "races_count": "Races",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            with bc2:
                st.markdown("##### ⚠️ Toughest Circuits")
                st.dataframe(
                    trend["worst_circuits"][["name", "avg_position", "podium_rate_pct", "races_count"]].rename(
                        columns={
                            "name": "Circuit",
                            "avg_position": "Avg Finish",
                            "podium_rate_pct": "Podium %",
                            "races_count": "Races",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # ---- 3. Team Strength ----
    elif view_mode == "Team Strength":
        sel_team = st.selectbox(
            "Select Constructor",
            bundle.modern_constructors,
            index=_default_index(bundle.modern_constructors, "Red Bull"),
            key="team_strength_select",
        )
        cid = bundle.constructor_name_to_id[sel_team]
        c_stats = constructor_analysis(bundle, cid)
        dom_all = constructor_dominance_analysis(bundle, constructor_id=None)

        if c_stats is not None:
            t1, t2, t3, t4 = st.columns(4)
            with t1:
                st.metric("Wins", f"{c_stats['wins']}", delta=f"{c_stats['win_rate']:.1f}% win rate", delta_color="off")
            with t2:
                st.metric("Podiums", f"{c_stats['podiums']}", delta=f"{c_stats['podium_rate']:.1f}% podium rate", delta_color="off")
            with t3:
                st.metric("Reliability (DNF Rate)", f"{c_stats['dnf_rate']:.1f}%", delta=f"{c_stats['dnfs']} retirements", delta_color="off")
            with t4:
                st.metric("Total Car Starts", f"{c_stats['total_races']:,}")

            rec_c = c_stats["recent_results"].copy()
            rec_c["Entry #"] = np.arange(1, len(rec_c) + 1)
            st.markdown("##### Recent Team Points Momentum (10-Entry Rolling Average)")
            team_chart = (
                alt.Chart(rec_c)
                .mark_area(
                    line={"color": "#E10600", "strokeWidth": 2.5},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(225,6,0,0.4)", offset=0),
                            alt.GradientStop(color="rgba(225,6,0,0.02)", offset=1),
                        ],
                        x1=1,
                        x2=1,
                        y1=1,
                        y2=0,
                    ),
                )
                .encode(
                    x=alt.X("Entry #:Q", title="Recent Car Entries"),
                    y=alt.Y("rolling_avg_points:Q", title="Avg Points per Entry"),
                    tooltip=[
                        alt.Tooltip("year:O", title="Season"),
                        alt.Tooltip("rolling_avg_points:Q", title="Rolling Avg Pts", format=".2f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(team_chart, width="stretch")

        if dom_all is not None and "constructor_summary" in dom_all:
            st.markdown("##### 👑 Modern-Era Constructor Dominance Leaderboard")
            summary_tbl = dom_all["constructor_summary"].head(10)[
                ["constructor_name", "total_wins", "total_podiums", "total_one_two", "avg_dominance_score"]
            ].rename(
                columns={
                    "constructor_name": "Team",
                    "total_wins": "Wins",
                    "total_podiums": "Podiums",
                    "total_one_two": "1–2 Finishes",
                    "avg_dominance_score": "Dominance Score",
                }
            )
            st.dataframe(summary_tbl, width="stretch", hide_index=True)

    # ---- 4. Track Records & Overtaking ----
    else:
        sel_circ = st.selectbox(
            "Select Circuit",
            bundle.modern_circuits,
            index=_default_index(bundle.modern_circuits, "Silverstone Circuit"),
            key="track_records_select",
        )
        circ_id = bundle.circuit_name_to_id[sel_circ]
        rec = circuit_records_analysis(bundle, circ_id)
        qual_impact, circuit_groups = qualifying_impact_analysis(bundle)

        if rec is not None:
            r1, r2, r3 = st.columns(3)
            with r1:
                st.metric("Modern-Era Races", f"{rec['races_held']}")
            with r2:
                avg_wg = f"P{rec['avg_winner_grid']:.1f}" if rec["avg_winner_grid"] is not None else "N/A"
                st.metric("Avg Winner Starting Grid", avg_wg)
            with r3:
                st.metric("Historical DNF Rate", f"{rec['dnf_rate_pct']:.1f}%")

            w1, w2 = st.columns(2)
            with w1:
                st.markdown("##### 🏆 Most Wins at This Track")
                win_df = rec["top_winners"].reset_index()
                win_df.columns = ["Driver", "Wins"]
                st.dataframe(win_df, width="stretch", hide_index=True)
            with w2:
                st.markdown("##### 🏭 Top Winning Teams")
                ctor_df = rec["top_constructors"].reset_index()
                ctor_df.columns = ["Team", "Wins"]
                st.dataframe(ctor_df, width="stretch", hide_index=True)

        q1, q2 = st.columns(2)
        with q1:
            st.markdown("##### 🎯 Starting Grid vs. Average Finish")
            qi_df = qual_impact.reset_index()
            qi_df = qi_df[qi_df["position"] <= 20]
            qi_chart = (
                alt.Chart(qi_df)
                .mark_line(point=True, color="#E10600", strokeWidth=2.5)
                .encode(
                    x=alt.X("position:Q", title="Qualifying Position"),
                    y=alt.Y("avg_finish_pos:Q", title="Average Finish Position"),
                    tooltip=[
                        alt.Tooltip("position:Q", title="Quali Pos"),
                        alt.Tooltip("avg_finish_pos:Q", title="Avg Finish", format=".2f"),
                        alt.Tooltip("avg_points:Q", title="Avg Points", format=".1f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(qi_chart, width="stretch")

        with q2:
            st.markdown("##### ⚡ Best Overtaking Circuits (Avg Overtakes / Entry)")
            top_overtake = (
                circuit_groups[circuit_groups["entries"] >= 40]
                .sort_values("overtakes_per_race", ascending=False)
                .head(10)
            )
            ot_chart = (
                alt.Chart(top_overtake)
                .mark_bar(cornerRadiusEnd=4, color="#00D2BE")
                .encode(
                    x=alt.X("overtakes_per_race:Q", title="Avg Positions Gained per Car"),
                    y=alt.Y("name:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("name:N", title="Circuit"),
                        alt.Tooltip("overtakes_per_race:Q", title="Avg Overtakes", format=".2f"),
                        alt.Tooltip("avg_positions_gained:Q", title="Net Pos Change", format="+.2f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(ot_chart, width="stretch")


# ===================================================
# TAB 4: HOW IT WORKS (FAN-FRIENDLY + OPTIONAL BENCHMARKS)
# ===================================================

with tab_how:
    st.markdown("#### 🧠 How the Prediction Engine Works — In Plain English")
    st.caption("No data-science degree required. Here is how raw F1 timing turns into race-day podium odds.")

    st.markdown(
        """
        <div class="explainer-card">
            <h4>🌲 What is a Random Forest?</h4>
            <p>
                Imagine asking <strong>300 virtual race engineers</strong> to independently predict whether a driver will
                finish on the podium. Each engineer looks at <strong>11 real pre-race clues</strong> — starting grid,
                qualifying pace gap to pole, recent 5-race form, 10-race podium rate, team points momentum, car
                reliability, pit-stop speed, driver &amp; team history at that exact circuit, and championship standings.
                Because every engineer sees a slightly different slice of past races (2010–present), averaging all 300
                votes cancels out individual blind spots and produces a sharp, reliable consensus.
            </p>
        </div>
        <div class="explainer-card">
            <h4>🎯 Why a <em>Calibrated</em> Random Forest?</h4>
            <p>
                Raw machine-learning votes can sometimes be overly optimistic (saying 85% when the real odds are 70%)
                or overly cautious. <strong>Probability calibration</strong> checks the forest's historical votes against
                real race outcomes and gently rescales them so the percentages mean what they say: when the model gives
                a driver a <strong>70% podium chance</strong>, historically roughly <strong>7 out of 10</strong> similar
                starts actually land on the podium.
            </p>
        </div>
        <div class="explainer-card">
            <h4>⏱️ How Practice Sessions Update Predictions</h4>
            <p>
                Before Friday's first session, the engine builds a <strong>Pre-Weekend Baseline</strong> using each
                driver's recent form, championship standing, and track history. As soon as <strong>FP1, FP2, FP3, or
                Qualifying</strong> finishes, we pull live lap times from OpenF1, strip out pit-out and slow cooldown
                laps, and blend each driver's <strong>single-lap speed (65%)</strong> with their <strong>long-run race
                pace (35%)</strong>. Feeding those updated pace gaps into the calibrated model immediately shows who
                gained or lost podium odds — tracked session by session in the <strong>Reaction Tracker</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📊 Technical Model Benchmarks (For Data Folks)", expanded=False):
        if model_metadata is not None:
            if model_metadata.get("version_warning"):
                st.warning(f"⚠️ {model_metadata['version_warning']}")

            meta_metrics = model_metadata.get("metrics", {})
            pos_meta = model_metadata.get("position_model", {}) or {}
            pos_metrics = pos_meta.get("metrics", {}) or {}

            train_yrs = model_metadata.get("train_years", [])
            test_yrs = model_metadata.get("test_years", [])
            train_span = f"{train_yrs[0]}–{train_yrs[1]}" if len(train_yrs) == 2 else "N/A"
            test_span = f"{test_yrs[0]}–{test_yrs[1]}" if len(test_yrs) == 2 else "N/A"

            st.caption(
                f"Podium Classifier: **{model_metadata.get('model_name', 'Unknown')}** • "
                f"Position Regressor: **{pos_meta.get('model_name', 'Unknown')}** • "
                f"Chronological Split: Train {train_span} ({model_metadata.get('n_train', 0):,} rows) / "
                f"Test {test_span} ({model_metadata.get('n_test', 0):,} rows) • "
                f"scikit-learn `{model_metadata.get('sklearn_version', 'Unknown')}`"
            )

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.metric("Holdout ROC-AUC", f"{meta_metrics.get('roc_auc', 0.0):.4f}")
            with b2:
                st.metric("Brier Score", f"{meta_metrics.get('brier_score', 0.0):.4f}")
            with b3:
                st.metric("Log Loss", f"{meta_metrics.get('log_loss', 0.0):.4f}")
            with b4:
                st.metric("Finish-Position MAE", f"{pos_metrics.get('mae', 0.0):.2f} pos")
        else:
            st.info("No `model_metadata.json` found. Run `python train.py` to generate benchmarks.")

        if not comparison_df.empty:
            st.markdown("##### Classifier Candidate Comparison")
            st.dataframe(comparison_df, width="stretch", hide_index=True)

        if model is not None and feature_cols:
            imp_df, imp_label = _extract_feature_importance(model, feature_cols)
            if imp_df is not None:
                st.markdown(f"##### Feature Importances ({imp_label})")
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
                    .properties(height=340)
                )
                st.altair_chart(imp_chart, width="stretch")
