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
│   ├── live.py              # Live Jolpica-F1 calendar/standings, OpenF1 practice pace & session reaction engine
│   ├── analytics.py         # Head-to-head, circuit records, driver trends, streaks, qualifying, dominance
│   └── reporting.py         # ReportLab PDF simulation report generator
├── train.py                 # Standalone CLI training & chronological evaluation pipeline
├── app.py                   # 4-tab fan-friendly Streamlit dashboard (live practice reactions + What-If + Altair)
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

## 📊 Dashboard Tabs (4 Fan-Friendly Views)

1. **🏁 Next Race & Practice** *(Default Home)*: Live **Jolpica-F1** calendar & championship standings + **OpenF1** practice/qualifying pace (`FP1`, `FP2`, `FP3`, `Qualifying`), plus an editable **Custom Practice Input** table and offline fallback. Displays Gold/Silver/Bronze predicted podium cards, a full-grid forecast table with Podium/Win progress bars, and the **📈 Session-by-Session Reaction Tracker** (**🔥 Biggest Risers**, **❄️ Biggest Fallers**, and an interactive Altair Weekend Momentum chart).
2. **🎛️ What-If Simulator**: Clean 4-column driver/team/circuit/grid selector with **One-Click Race Scenario Presets** (`Standard Dry`, `Wet Chaos`, `Aggressive Push`, `Tyre Whisperer`, `Reliability Gamble`), an optional collapsed **Advanced Strategy Sliders** expander, plain-English KPI cards, a **"What's helping vs. hurting this driver?"** explainability chart, a P1–P20 grid curve, and CSV/PDF report exports.
3. **🏆 Drivers, Teams & Tracks**: Unified modern-era (2010–present) explorer switching cleanly between **Driver vs Driver**, **Driver Form & Streaks**, **Team Strength**, and **Track Records & Overtaking**.
4. **🧠 How It Works**: Plain-English fan guide explaining Random Forests, probability calibration, and how practice sessions update race-day odds, paired with an optional collapsed **Technical Model Benchmarks** expander (`model_metadata.json`, `model_comparison.csv`, and calibration-safe feature importances).

---

## 🧠 ML Pipeline Highlights

- **11 Real Pre-Race Features (Zero Leakage / Zero Train–Serve Skew)**: Shared `f1_engine/features.py` computes strictly prior-race rolling/expanding features for both `train.py` and the O(1) runtime `PreRaceFeatureStore`.
- **Calibrated Podium Classifier + Finish Position Regressor**: Dual-model inference combining calibrated podium probabilities (`f1_model.pkl`) with continuous `P1`–`P20` finish-position regression (`f1_position_model.pkl`), cleanly decoupled from the post-ML What-If Strategy Layer.
- **Per-Prediction Explainability**: `explain_prediction()` attributes each prediction's podium odds to individual pre-race signals (exact standardized log-odds for linear models; baseline finite-difference probability deltas for calibrated tree ensembles).
- **Dynamic Finished Status Classification**: Automatically detects all classified finish status codes (`Finished` and `+N Lap(s)`) from `status.csv` rather than hardcoding status IDs.
- **Version Safety**: `load_model_artifacts()` checks `model_metadata.json["sklearn_version"]` against the runtime scikit-learn version and surfaces a warning in the UI on mismatch.
