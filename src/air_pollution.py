"""Component 1: Air Pollution Prediction (Regression Pipeline).

Predicts hourly NO2(GT) concentration (µg/m³) from low-cost metal-oxide air
sensors, meteorology, and calendar features using the UCI Air Quality schema.
Compares Linear Regression, Random Forest Regressor, and XGBoost Regressor
using a chronological train/test split to prevent temporal leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - graceful fallback only if xgboost missing
    XGBRegressor = None  # type: ignore[assignment]
    HAS_XGBOOST = False

from src.config import (
    AIR_FEATURE_COLS,
    AIR_MODEL_PATH,
    AIR_RAW_PATH,
    AIR_REPORT_PATH,
    AIR_SENSOR_FEATURES,
    AIR_TARGET_COL,
    ensure_directories,
)


def _detect_air_csv_format(csv_path: Path) -> Tuple[str, str]:
    """Auto-detect delimiter and decimal separator for UCI Air Quality CSVs."""
    sample_lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:5]
    header = sample_lines[0] if sample_lines else ""
    if ";" in header:
        return ";", ","
    return ",", "."


def load_air_quality_data(csv_path: Path = AIR_RAW_PATH) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, clean, and engineer temporal features from AirQualityUCI.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Air quality dataset not found at {csv_path}. "
            "Run `python scripts/generate_sample_data.py` or place AirQualityUCI.csv there."
        )

    sep, decimal = _detect_air_csv_format(csv_path)
    df = pd.read_csv(
        csv_path,
        sep=sep,
        decimal=decimal,
        na_values=["-200", "-200.0", "-200,0", ""],
        low_memory=False,
    )

    # Drop completely empty trailing columns (official UCI CSV ends with ';;')
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.dropna(how="all").copy()

    # Standardize numeric columns
    for col in df.columns:
        if col not in ("Date", "Time"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # Guard against numeric -200 sentinel remaining after conversion
            df.loc[df[col] == -200, col] = np.nan

    # Parse datetime (official UCI uses DD/MM/YYYY and HH.MM.SS)
    if "Date" in df.columns and "Time" in df.columns:
        time_clean = df["Time"].astype(str).str.replace(".", ":", regex=False)
        dt = pd.to_datetime(
            df["Date"].astype(str).str.strip() + " " + time_clean.str.strip(),
            dayfirst=True,
            errors="coerce",
        )
        df["timestamp"] = dt
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        df["hour"] = df["timestamp"].dt.hour.astype(float)
        df["day_of_week"] = df["timestamp"].dt.dayofweek.astype(float)
        df["month"] = df["timestamp"].dt.month.astype(float)
    else:
        df["timestamp"] = pd.date_range("2024-01-01", periods=len(df), freq="h")
        df["hour"] = df["timestamp"].dt.hour.astype(float)
        df["day_of_week"] = df["timestamp"].dt.dayofweek.astype(float)
        df["month"] = df["timestamp"].dt.month.astype(float)

    raw_rows = int(len(df))
    missing_before = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in AIR_SENSOR_FEATURES + [AIR_TARGET_COL]
        if col in df.columns
    }

    # Drop rows with missing target OR where all sensor features are missing
    df_clean = df.dropna(subset=[AIR_TARGET_COL]).copy()
    df_clean = df_clean[df_clean[AIR_SENSOR_FEATURES].notna().any(axis=1)].reset_index(drop=True)

    meta = {
        "source_file": str(csv_path.name),
        "raw_rows": raw_rows,
        "clean_rows": int(len(df_clean)),
        "dropped_rows": int(raw_rows - len(df_clean)),
        "missing_pct_before_clean": missing_before,
        "target_stats": {
            "mean": round(float(df_clean[AIR_TARGET_COL].mean()), 2),
            "std": round(float(df_clean[AIR_TARGET_COL].std()), 2),
            "min": round(float(df_clean[AIR_TARGET_COL].min()), 2),
            "median": round(float(df_clean[AIR_TARGET_COL].median()), 2),
            "p90": round(float(df_clean[AIR_TARGET_COL].quantile(0.90)), 2),
            "max": round(float(df_clean[AIR_TARGET_COL].max()), 2),
        },
        "date_range": {
            "start": df_clean["timestamp"].min().isoformat(timespec="hours"),
            "end": df_clean["timestamp"].max().isoformat(timespec="hours"),
        },
    }
    return df_clean, meta


def _build_regressors(random_state: int = 42) -> Dict[str, Pipeline]:
    """Create candidate regression pipelines for fair side-by-side comparison."""
    models: Dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=220,
                        max_depth=14,
                        min_samples_leaf=3,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost Regressor"] = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=260,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=random_state,
                        n_jobs=4,
                        verbosity=0,
                    ),
                ),
            ]
        )
    else:
        models["Gradient Boosting Regressor"] = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.06,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    return models


def _extract_feature_importances(pipeline: Pipeline, feature_names: List[str]) -> Dict[str, float]:
    """Extract normalized feature importances or absolute standardized coefficients."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float))
    else:
        return {}
    total = float(raw.sum())
    if total <= 0:
        return {name: 0.0 for name in feature_names}
    normalized = raw / total
    pairs = sorted(zip(feature_names, normalized), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 4) for k, v in pairs}


def train_air_pollution_models(
    csv_path: Path = AIR_RAW_PATH,
    model_path: Path = AIR_MODEL_PATH,
    report_path: Path = AIR_REPORT_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train, chronologically evaluate, compare, and persist the best air model."""
    ensure_directories()
    df, data_meta = load_air_quality_data(csv_path)

    X = df[AIR_FEATURE_COLS].copy()
    y = df[AIR_TARGET_COL].astype(float).copy()

    # Chronological 80/20 split avoids future-to-past autocorrelation leakage
    split_idx = int(len(df) * (1.0 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    ts_test = df["timestamp"].iloc[split_idx:]

    candidates = _build_regressors(random_state=random_state)
    comparison: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    predictions: Dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, None)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        fitted_models[name] = pipe
        predictions[name] = preds
        comparison.append(
            {
                "model": name,
                "rmse": round(rmse, 3),
                "mae": round(mae, 3),
                "r2": round(r2, 4),
            }
        )

    # Sort best by lowest RMSE
    comparison_sorted = sorted(comparison, key=lambda r: r["rmse"])
    best_name = comparison_sorted[0]["model"]
    best_model = fitted_models[best_name]
    best_preds = predictions[best_name]

    # Sample up to 240 test points for crisp interactive Plotly charts
    step = max(1, len(y_test) // 240)
    sample_idx = np.arange(0, len(y_test), step)[:240]
    eval_samples = {
        "timestamps": [ts_test.iloc[i].isoformat(timespec="hours") for i in sample_idx],
        "actual": [round(float(y_test.iloc[i]), 2) for i in sample_idx],
        "predicted": [round(float(best_preds[i]), 2) for i in sample_idx],
        "residual": [round(float(y_test.iloc[i] - best_preds[i]), 2) for i in sample_idx],
    }

    feature_medians = {col: round(float(X_train[col].median()), 4) for col in AIR_FEATURE_COLS}
    feature_ranges = {
        col: {
            "min": round(float(X[col].quantile(0.01)), 3),
            "max": round(float(X[col].quantile(0.99)), 3),
            "median": round(float(X[col].median()), 3),
        }
        for col in AIR_FEATURE_COLS
    }

    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "target_col": AIR_TARGET_COL,
        "feature_cols": AIR_FEATURE_COLS,
        "feature_medians": feature_medians,
        "feature_ranges": feature_ranges,
        "best_metrics": comparison_sorted[0],
        "xgboost_used": HAS_XGBOOST,
    }
    joblib.dump(artifact, model_path)

    report = {
        "component": "Air Pollution Prediction (Regression)",
        "target_pollutant": AIR_TARGET_COL,
        "unit": "µg/m³",
        "split_strategy": f"Chronological {int((1 - test_size) * 100)}/{int(test_size * 100)} train/test split",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_cols": AIR_FEATURE_COLS,
        "excluded_reference_cols": ["CO(GT)", "NMHC(GT)", "C6H6(GT)", "NOx(GT)"],
        "best_model": best_name,
        "best_metrics": comparison_sorted[0],
        "model_comparison": comparison_sorted,
        "feature_importances": _extract_feature_importances(best_model, AIR_FEATURE_COLS),
        "evaluation_samples": eval_samples,
        "data_summary": data_meta,
        "limitations": [
            "Reference gas analyzers (NOx, CO, C6H6, NMHC) are excluded to mirror low-cost sensor station deployment and avoid target leakage.",
            "Metal-oxide sensors (PT08.S1–S5) exhibit cross-sensitivity, humidity dependence, and gradual drift over long periods; periodic recalibration is required.",
            "Hourly single-station measurements do not capture neighborhood-level spatial variation across a whole city.",
            "Chronological splitting evaluates near-future generalization, but sudden unprecedented events (wildfires, festivals) may lie outside the training range.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_air_artifact(model_path: Path = AIR_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Safely load saved air pollution model artifact, returning None if unavailable."""
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


def predict_no2(
    features: Optional[Dict[str, Optional[float]]],
    artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict NO2(GT) (µg/m³) with graceful handling of missing artifact or partial inputs."""
    if artifact is None:
        artifact = load_air_artifact()
    if artifact is None:
        return {
            "available": False,
            "reason": "Air pollution model artifact is missing. Run train_all.py first.",
            "predicted_no2": None,
        }
    if not features:
        return {
            "available": False,
            "reason": "Air sensor inputs were not provided.",
            "predicted_no2": None,
        }

    feature_cols: List[str] = artifact["feature_cols"]
    medians: Dict[str, float] = artifact["feature_medians"]

    provided_count = 0
    imputed_cols: List[str] = []
    row: Dict[str, float] = {}
    for col in feature_cols:
        val = features.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[col] = medians[col]
            imputed_cols.append(col)
        else:
            row[col] = float(val)
            provided_count += 1

    if provided_count == 0:
        return {
            "available": False,
            "reason": "All air sensor input fields were blank.",
            "predicted_no2": None,
        }

    # Require at least 2 core sensor readings to avoid fabricating predictions purely from calendar time
    sensor_provided = sum(
        1
        for col in AIR_SENSOR_FEATURES
        if features.get(col) is not None and not (isinstance(features.get(col), float) and np.isnan(features.get(col)))
    )
    if sensor_provided < 2:
        return {
            "available": False,
            "reason": "At least 2 air/weather sensor readings are required for a reliable NO₂ estimate.",
            "predicted_no2": None,
        }

    X_df = pd.DataFrame([row], columns=feature_cols)
    pred = float(max(0.0, artifact["pipeline"].predict(X_df)[0]))
    rmse = float(artifact["best_metrics"]["rmse"])

    return {
        "available": True,
        "predicted_no2": round(pred, 2),
        "unit": "µg/m³",
        "model_name": artifact["model_name"],
        "estimated_interval": [round(max(0.0, pred - rmse), 1), round(pred + rmse, 1)],
        "imputed_features": imputed_cols,
        "partial_input": len(imputed_cols) > 0,
    }


if __name__ == "__main__":
    result = train_air_pollution_models()
    print(f"Best Air Model: {result['best_model']} -> {result['best_metrics']}")
