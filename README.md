# 🏎️ Formula 1 Race Intelligence Engine

An ML-powered Formula 1 race outcome simulation and modern-era (2010–present) historical analytics engine built with a decoupled, Streamlit-free Python core (`f1_engine/`), a reproducible chronological training pipeline (`train.py`), and an interactive **Streamlit + Altair** dashboard (`app.py`).

---

## 🏗️ Architecture

```text
f1-capstone-ml/
├── f1_engine/               # Streamlit-free core package (pure pandas/NumPy/scikit-learn)
│   ├── __init__.py          # Public API exports
│   ├── config.py            # Paths, F1 scoring tables, 11 pre-race feature & encoding constants
│   ├── data.py              # F1DataBundle, dynamic finished-status IDs, model artifact loaders
│   ├── features.py          # Leak-free pre-race feature engineering, PreRaceFeatureStore & explainability
│   ├── simulation.py        # Decoupled grid sweeps, position regressor, strategy deltas, Monte Carlo, DNF & sensitivity
│   ├── analytics.py         # Head-to-head, circuit records, driver trends, streaks, qualifying, dominance
│   └── reporting.py         # ReportLab PDF simulation report generator
├── train.py                 # Standalone CLI training & chronological evaluation pipeline
├── app.py                   # 11-tab Streamlit dashboard (thin cache wrappers + session state + Altair)
├── tests/                   # Pytest unit & integration test suite
├── datasets/                # Historical Ergast F1 CSV datasets (races, results, drivers, etc.)
├── pyproject.toml           # Package metadata, dependencies, Ruff & Pytest configuration
└── .streamlit/              # Dark F1 theme configuration
```

---

## ⚡ Quickstart

### 1. Install dependencies (editable + dev tools)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Train & evaluate the ML models
```bash
python train.py
```
Builds 11 strictly leak-free historical pre-race features (grid, qualifying gap to pole, rolling driver form & podium rate, rolling constructor points & DNF risk, team median pit-stop duration, driver/constructor circuit podium affinity, and pre-race championship standings), evaluates calibrated **Podium Classifiers** (**Logistic Regression**, **Random Forest**, **Gradient Boosting**, **Hist Gradient Boosting**) and **Finish Position Regressors** (**Ridge**, **Gradient Boosting Regressor**, **Random Forest Regressor**) on a chronological split (2010–2022 train / 2023+ test), and exports:
- `f1_model.pkl` — best calibrated podium probability classifier (by holdout ROC-AUC / calibration)
- `f1_position_model.pkl` — best continuous finish-position regressor (`P1`–`P20`) by holdout MAE
- `f1_model_features.pkl` — ordered 11-feature pre-race schema
- `model_metadata.json` — classifier & position-regressor names, `sklearn_version`, split years, and holdout test metrics
- `model_comparison.csv` — full benchmark table (Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, Brier Score)

### 3. Launch the Streamlit dashboard
```bash
streamlit run app.py
```

### 4. Run tests & linting
```bash
pytest
ruff check .
```

---

## 📊 Dashboard Tabs (11 Interactive Views)

1. **🏁 Race Sim**: Displays the **Real Pre-Race ML Baseline** vs **What-If Strategy Adjusted** podium probability (eliminating double-counting), **ML Predicted Finish Position** from `f1_position_model.pkl`, expected points, 5,000-run Monte Carlo (`P10 / P50 / P90`), historical DNF probability, an interactive **"Why This Prediction?"** per-prediction feature contribution chart + real pre-race stats table, vectorized P1–P20 grid sweeps, and CSV/PDF report exports—persisted in `st.session_state`.
2. **🧠 Model Brain**: Displays `model_metadata.json` details for both the **Calibrated Podium Classifier** (ROC-AUC, Accuracy, F1, Log Loss, Brier Score) and **Finish Position Regressor** (MAE, RMSE, R², candidate comparison), calibration-safe feature importances, and dynamic model comparison charts.
3. **🗺️ Circuits**: Interactive global map and searchable directory of modern-era F1 circuits.
4. **👥 Driver Matchup**: Head-to-head comparison across shared races with podium counts, win/head-to-head records, cumulative points progression, and inverted-Y finish position timelines.
5. **🏆 Circuit Records**: Per-circuit race count, average winner starting grid, historical DNF rate, and top drivers/constructors.
6. **📈 Driver Trends**: Career podium rate, rolling average finish position (inverted Y-axis), rolling podium rate, and best/challenging circuit affinity tables.
7. **🏭 Constructor**: Team wins, podiums, win/podium/DNF rates, and 10-entry rolling points momentum.
8. **🎯 Strategy Lab**: Parameter sensitivity curves sweeping the decoupled **What-If Race Strategy Layer** (pit crew, form, reliability risk, aggression, teammate pressure) over the fixed historical pre-race ML baseline.
9. **🔄 Qualifying**: Qualifying-to-finish translation curves and circuit-level `Avg Positions Gained` (positive = drivers typically finish ahead of qualifying) and overtaking metrics.
10. **🔥 Streaks**: Longest/current podium streaks, win streaks, DNF streaks, and an Altair inverted-Y chart of the last 10 finishes with podiums highlighted.
11. **👑 Dominance**: Season-by-season constructor dominance score, points share, 1–2 finishes, and peak season highlights.

---

## 🧠 ML Pipeline Highlights

- **11 Real Pre-Race Features (Zero Leakage / Zero Train–Serve Skew)**: Shared `f1_engine/features.py` computes strictly prior-race rolling/expanding features for both `train.py` and the O(1) runtime `PreRaceFeatureStore`.
- **Calibrated Podium Classifier + Finish Position Regressor**: Dual-model inference combining calibrated podium probabilities (`f1_model.pkl`) with continuous `P1`–`P20` finish-position regression (`f1_position_model.pkl`), cleanly decoupled from the post-ML What-If Strategy Layer.
- **Per-Prediction Explainability**: `explain_prediction()` attributes each prediction's podium odds to individual pre-race signals (exact standardized log-odds for linear models; baseline finite-difference probability deltas for calibrated tree ensembles).
- **Dynamic Finished Status Classification**: Automatically detects all classified finish status codes (`Finished` and `+N Lap(s)`) from `status.csv` rather than hardcoding status IDs.
- **Version Safety**: `load_model_artifacts()` checks `model_metadata.json["sklearn_version"]` against the runtime scikit-learn version and surfaces a warning in the UI on mismatch.
