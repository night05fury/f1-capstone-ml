"""Standalone, reproducible CLI training script for F1 podium & position models.

Usage:
    python train.py
    python train.py --datasets-dir datasets --split-year 2022
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_engine.config import (
    COMPARISON_PATH,
    DATASETS_DIR,
    DEFAULT_RANDOM_SEED,
    FEATURES_PATH,
    METADATA_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    MODERN_ERA_START_YEAR,
    POSITION_MODEL_PATH,
)
from f1_engine.features import build_prerace_feature_frame


def build_training_dataframe(
    datasets_dir: Path = DATASETS_DIR,
    start_year: int = MODERN_ERA_START_YEAR,
) -> pd.DataFrame:
    """Delegate to the shared leak-free pre-race feature pipeline."""
    return build_prerace_feature_frame(datasets_dir=datasets_dir, start_year=start_year)


def get_candidate_models(seed: int = DEFAULT_RANDOM_SEED) -> dict[str, Any]:
    """Return candidate podium classifiers for chronological evaluation."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            random_state=seed,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=seed,
        ),
    }


def get_candidate_position_models(seed: int = DEFAULT_RANDOM_SEED) -> dict[str, Any]:
    """Return candidate finish-position regressors for chronological evaluation."""
    return {
        "Ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def _evaluate_classifier(
    name: str,
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute classification and calibration metrics on the holdout test split."""
    preds = estimator.predict(X_test)
    probas = estimator.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": float(accuracy_score(y_test, preds)),
        "Precision": float(precision_score(y_test, preds, zero_division=0)),
        "Recall": float(recall_score(y_test, preds, zero_division=0)),
        "F1 Score": float(f1_score(y_test, preds, zero_division=0)),
        "ROC AUC": float(roc_auc_score(y_test, probas)),
        "Log Loss": float(log_loss(y_test, probas)),
        "Brier Score": float(brier_score_loss(y_test, probas)),
    }


def train_and_evaluate(
    datasets_dir: Path = DATASETS_DIR,
    start_year: int = MODERN_ERA_START_YEAR,
    split_year: int = 2022,
    model_path: Path = MODEL_PATH,
    position_model_path: Path = POSITION_MODEL_PATH,
    features_path: Path = FEATURES_PATH,
    metadata_path: Path = METADATA_PATH,
    comparison_path: Path = COMPARISON_PATH,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train podium classifiers & position regressors on ``year <= split_year``."""
    df_model = build_prerace_feature_frame(datasets_dir=datasets_dir, start_year=start_year)

    train_df = df_model[df_model["year"] <= split_year]
    test_df = df_model[df_model["year"] > split_year]

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split at year <= {split_year} produced empty partition "
            f"(n_train={len(train_df)}, n_test={len(test_df)})."
        )

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["Podium"]
    X_test = test_df[MODEL_FEATURES]
    y_test = test_df["Podium"]

    # =========================================
    # 1. PODIUM CLASSIFIER BENCHMARK
    # =========================================
    base_candidates = get_candidate_models(seed=seed)
    fitted_models: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for name, estimator in base_candidates.items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        rows.append(_evaluate_classifier(name, estimator, X_test, y_test))

    # Calibrate the top base classifier (by ROC AUC, tie-break lower Brier Score)
    base_df = pd.DataFrame(rows).sort_values(
        ["ROC AUC", "Brier Score"], ascending=[False, True]
    )
    top_base_name = str(base_df.iloc[0]["Model"])
    calibrated_name = f"{top_base_name} (Calibrated)"
    calibrated_clf = CalibratedClassifierCV(
        estimator=clone(base_candidates[top_base_name]),
        method="sigmoid",
        cv=5,
    )
    calibrated_clf.fit(X_train, y_train)
    fitted_models[calibrated_name] = calibrated_clf
    rows.append(_evaluate_classifier(calibrated_name, calibrated_clf, X_test, y_test))

    comparison_df = (
        pd.DataFrame(rows)
        .sort_values(["ROC AUC", "Brier Score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_path, index=False)

    best_row = comparison_df.iloc[0]
    best_name = str(best_row["Model"])
    best_model = fitted_models[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path, compress=3)
    joblib.dump(list(MODEL_FEATURES), features_path)

    # =========================================
    # 2. EXPECTED FINISH POSITION REGRESSOR
    # =========================================
    y_pos_train = train_df["positionOrder"]
    y_pos_test = test_df["positionOrder"]

    pos_candidates = get_candidate_position_models(seed=seed)
    fitted_pos_models: dict[str, Any] = {}
    pos_rows: list[dict[str, Any]] = []

    for name, reg in pos_candidates.items():
        reg.fit(X_train, y_pos_train)
        fitted_pos_models[name] = reg
        pos_preds = np.clip(reg.predict(X_test), 1.0, 20.0)
        pos_rows.append(
            {
                "Model": name,
                "MAE": float(mean_absolute_error(y_pos_test, pos_preds)),
                "RMSE": float(root_mean_squared_error(y_pos_test, pos_preds)),
                "R2": float(r2_score(y_pos_test, pos_preds)),
            }
        )

    pos_comparison_df = (
        pd.DataFrame(pos_rows)
        .sort_values(["MAE", "RMSE"], ascending=[True, True])
        .reset_index(drop=True)
    )
    best_pos_row = pos_comparison_df.iloc[0]
    best_pos_name = str(best_pos_row["Model"])
    best_pos_model = fitted_pos_models[best_pos_name]

    position_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pos_model, position_model_path, compress=3)

    # =========================================
    # 3. METADATA ARTIFACT
    # =========================================
    metadata: dict[str, Any] = {
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_years": [int(train_df["year"].min()), int(train_df["year"].max())],
        "test_years": [int(test_df["year"].min()), int(test_df["year"].max())],
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "metrics": {
            "accuracy": round(float(best_row["Accuracy"]), 4),
            "precision": round(float(best_row["Precision"]), 4),
            "recall": round(float(best_row["Recall"]), 4),
            "f1_score": round(float(best_row["F1 Score"]), 4),
            "roc_auc": round(float(best_row["ROC AUC"]), 4),
            "log_loss": round(float(best_row["Log Loss"]), 4),
            "brier_score": round(float(best_row["Brier Score"]), 4),
        },
        "position_model": {
            "model_name": best_pos_name,
            "metrics": {
                "mae": round(float(best_pos_row["MAE"]), 4),
                "rmse": round(float(best_pos_row["RMSE"]), 4),
                "r2": round(float(best_pos_row["R2"]), 4),
            },
            "candidates": [
                {
                    "model_name": str(r["Model"]),
                    "mae": round(float(r["MAE"]), 4),
                    "rmse": round(float(r["RMSE"]), 4),
                    "r2": round(float(r["R2"]), 4),
                }
                for _, r in pos_comparison_df.iterrows()
            ],
        },
        "features": list(MODEL_FEATURES),
    }

    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return comparison_df, metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate F1 podium & finish-position models chronologically."
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DATASETS_DIR,
        help="Directory containing Ergast F1 CSV datasets.",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=MODERN_ERA_START_YEAR,
        help="First F1 season to include (default: 2010).",
    )
    parser.add_argument(
        "--split-year",
        type=int,
        default=2022,
        help="Last season in training split; later seasons form the test split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    comparison_df, metadata = train_and_evaluate(
        datasets_dir=args.datasets_dir,
        start_year=args.start_year,
        split_year=args.split_year,
        seed=args.seed,
    )
    print("\nPodium Classifier Comparison (Chronological Split):")
    print(comparison_df.to_string(index=False))
    print(
        f"\nSelected podium classifier: {metadata['model_name']} "
        f"(ROC AUC={metadata['metrics']['roc_auc']:.4f}, "
        f"Log Loss={metadata['metrics']['log_loss']:.4f}, "
        f"Brier={metadata['metrics']['brier_score']:.4f})"
    )

    pos_meta = metadata["position_model"]
    print("\nFinish Position Regressor Comparison (Chronological Split):")
    print(pd.DataFrame(pos_meta["candidates"]).to_string(index=False))
    print(
        f"\nSelected position regressor: {pos_meta['model_name']} "
        f"(MAE={pos_meta['metrics']['mae']:.4f}, "
        f"RMSE={pos_meta['metrics']['rmse']:.4f}, "
        f"R2={pos_meta['metrics']['r2']:.4f})"
    )
    print(f"\nSaved podium model to {MODEL_PATH}")
    print(f"Saved position model to {POSITION_MODEL_PATH}")
    print(f"Saved features to {FEATURES_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")
    print(f"Saved comparison table to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
