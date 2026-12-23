"""Component 2: Water Quality Classification & Anomaly Detection.

Uses the Kaggle Water Potability schema:
- Task 1 (Supervised Classification): Compares Logistic Regression, Random Forest,
  and Gradient Boosting / XGBoost with median imputation inside sklearn Pipelines.
- Task 2 (Unsupervised Anomaly Detection): Trains IsolationForest on the same
  water chemistry features *without* labels to flag unusual or potentially
  contaminated samples independently of noisy potability annotations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore[assignment]
    HAS_XGBOOST = False

from src.config import (
    WATER_ANOMALY_PATH,
    WATER_CLASSIFIER_PATH,
    WATER_FEATURE_COLS,
    WATER_RAW_PATH,
    WATER_REPORT_PATH,
    WATER_TARGET_COL,
    ensure_directories,
)

WATER_LIMITATIONS: List[str] = [
    "Label noise & weak separability: In the public Kaggle Water Potability dataset, potability labels are only weakly explained by the 9 measured physicochemical features (even strong ensembles typically achieve modest ROC-AUC ~0.60–0.70).",
    "Class imbalance: Roughly 61% of samples are labeled Non-Potable (0) vs. 39% Potable (1), so Accuracy alone can be misleading; Precision, Recall, F1, and ROC-AUC must be reviewed together.",
    "Substantial missingness: Key parameters such as Sulfate (~24%), pH (~15%), and Trihalomethanes (~5%) contain missing values; median imputation preserves sample size but can blur extreme tail signals.",
    "Missing biological & trace hazards: No microbial counts (e.g., E. coli, coliform bacteria), heavy metals (lead, arsenic), or pesticide concentrations are present—so a high classifier score NEVER guarantees water is safe to drink.",
    "Why anomaly detection is essential: Because supervised labels may be noisy or miss novel contamination events, Isolation Forest operates completely without labels to flag statistically unusual chemical profiles for urgent lab verification.",
]


def load_water_data(csv_path: Path = WATER_RAW_PATH) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and summarize the Water Potability dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Water quality dataset not found at {csv_path}. "
            "Run `python scripts/generate_sample_data.py` or place water_potability.csv there."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in WATER_FEATURE_COLS + [WATER_TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Water CSV missing required columns: {missing_cols}")

    for col in WATER_FEATURE_COLS + [WATER_TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[WATER_TARGET_COL]).reset_index(drop=True)
    df[WATER_TARGET_COL] = df[WATER_TARGET_COL].astype(int)

    class_counts = df[WATER_TARGET_COL].value_counts().sort_index().to_dict()
    total = len(df)
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in WATER_FEATURE_COLS
    }

    meta = {
        "source_file": str(csv_path.name),
        "total_rows": int(total),
        "missing_pct": missing_pct,
        "class_distribution": {
            "non_potable_0": int(class_counts.get(0, 0)),
            "potable_1": int(class_counts.get(1, 0)),
            "potable_pct": round(float(class_counts.get(1, 0) / max(total, 1) * 100.0), 2),
        },
    }
    return df, meta


def _build_classifiers(random_state: int = 42, scale_pos_weight: float = 1.56) -> Dict[str, Pipeline]:
    """Create candidate classification pipelines handling missing values cleanly."""
    models: Dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=260,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting Classifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        max_depth=3,
                        learning_rate=0.05,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost Classifier"] = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=4,
                        verbosity=0,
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
        raw = np.abs(np.asarray(estimator.coef_[0], dtype=float))
    else:
        return {}
    total = float(raw.sum())
    if total <= 0:
        return {name: 0.0 for name in feature_names}
    pairs = sorted(zip(feature_names, raw / total), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 4) for k, v in pairs}


def train_water_quality_models(
    csv_path: Path = WATER_RAW_PATH,
    classifier_path: Path = WATER_CLASSIFIER_PATH,
    anomaly_path: Path = WATER_ANOMALY_PATH,
    report_path: Path = WATER_REPORT_PATH,
    test_size: float = 0.2,
    contamination: float = 0.06,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train water potability classifier and unsupervised IsolationForest detector."""
    ensure_directories()
    df, data_meta = load_water_data(csv_path)

    X = df[WATER_FEATURE_COLS].copy()
    y = df[WATER_TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    scale_pos_weight = neg_count / pos_count

    candidates = _build_classifiers(random_state=random_state, scale_pos_weight=scale_pos_weight)
    comparison: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    roc_data: Dict[str, Dict[str, List[float]]] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        auc = float(roc_auc_score(y_test, probs))

        fitted_models[name] = pipe
        comparison.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(auc, 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, probs)
        step = max(1, len(fpr) // 100)
        roc_data[name] = {
            "fpr": [round(float(v), 4) for v in fpr[::step]] + ([1.0] if fpr[-1] != 1.0 else []),
            "tpr": [round(float(v), 4) for v in tpr[::step]] + ([1.0] if tpr[-1] != 1.0 else []),
        }

    # Select best classifier by ROC-AUC, tie-break by F1
    comparison_sorted = sorted(comparison, key=lambda r: (r["roc_auc"], r["f1"]), reverse=True)
    best_name = comparison_sorted[0]["model"]
    best_clf = fitted_models[best_name]
    best_preds = best_clf.predict(X_test)
    cm = confusion_matrix(y_test, best_preds).tolist()

    # Save training medians & quantiles for clean imputation / UI bounds
    feature_medians = {col: round(float(X_train[col].median()), 4) for col in WATER_FEATURE_COLS}
    feature_ranges = {
        col: {
            "min": round(float(X[col].quantile(0.01)), 3),
            "max": round(float(X[col].quantile(0.99)), 3),
            "median": round(float(X[col].median()), 3),
        }
        for col in WATER_FEATURE_COLS
    }

    classifier_artifact = {
        "model_name": best_name,
        "pipeline": best_clf,
        "feature_cols": WATER_FEATURE_COLS,
        "feature_medians": feature_medians,
        "feature_ranges": feature_ranges,
        "best_metrics": comparison_sorted[0],
        "xgboost_used": HAS_XGBOOST,
    }
    joblib.dump(classifier_artifact, classifier_path)

    # -----------------------------------------------------------------------
    # Task 2: Unsupervised Anomaly Detection (Isolation Forest) — NO LABELS
    # -----------------------------------------------------------------------
    anomaly_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "detector",
                IsolationForest(
                    n_estimators=250,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    anomaly_pipeline.fit(X_train)

    train_scores = anomaly_pipeline.decision_function(X_train)
    test_scores = anomaly_pipeline.decision_function(X_test)
    test_flags = anomaly_pipeline.predict(X_test) == -1  # True = anomalous

    anomalies_count = int(test_flags.sum())
    anomalies_non_potable = int(((test_flags) & (y_test.to_numpy() == 0)).sum())
    anomalies_potable = int(((test_flags) & (y_test.to_numpy() == 1)).sum())

    # Histogram of training anomaly scores for Tab 3 interactive visualization
    hist_counts, hist_edges = np.histogram(train_scores, bins=30)

    score_quantiles = {
        "min": round(float(np.min(train_scores)), 4),
        "p05": round(float(np.quantile(train_scores, 0.05)), 4),
        "p10": round(float(np.quantile(train_scores, 0.10)), 4),
        "p15": round(float(np.quantile(train_scores, 0.15)), 4),
        "median": round(float(np.median(train_scores)), 4),
        "p95": round(float(np.quantile(train_scores, 0.95)), 4),
        "max": round(float(np.max(train_scores)), 4),
    }

    anomaly_artifact = {
        "model_name": "Isolation Forest",
        "pipeline": anomaly_pipeline,
        "feature_cols": WATER_FEATURE_COLS,
        "feature_medians": feature_medians,
        "contamination": contamination,
        "score_quantiles": score_quantiles,
        "train_scores_ref": np.sort(train_scores).tolist(),
    }
    joblib.dump(anomaly_artifact, anomaly_path)

    report = {
        "component": "Water Quality Classification & Anomaly Detection",
        "target_col": WATER_TARGET_COL,
        "split_strategy": f"Stratified {int((1 - test_size) * 100)}/{int(test_size * 100)} train/test split",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_cols": WATER_FEATURE_COLS,
        "best_model": best_name,
        "best_metrics": comparison_sorted[0],
        "model_comparison": comparison_sorted,
        "confusion_matrix": {
            "labels": ["Non-Potable (0)", "Potable (1)"],
            "matrix": cm,
        },
        "roc_curves": roc_data,
        "feature_importances": _extract_feature_importances(best_clf, WATER_FEATURE_COLS),
        "anomaly_detection": {
            "algorithm": "IsolationForest (unsupervised, label-free)",
            "contamination_setting": contamination,
            "test_anomalies_flagged": anomalies_count,
            "test_anomaly_rate_pct": round(float(anomalies_count / max(len(X_test), 1) * 100.0), 2),
            "flagged_among_non_potable_label": anomalies_non_potable,
            "flagged_among_potable_label": anomalies_potable,
            "non_potable_share_of_anomalies_pct": round(
                float(anomalies_non_potable / max(anomalies_count, 1) * 100.0), 2
            ),
            "score_quantiles": score_quantiles,
            "train_score_histogram": {
                "counts": [int(c) for c in hist_counts],
                "edges": [round(float(e), 4) for e in hist_edges],
            },
        },
        "data_summary": data_meta,
        "limitations": WATER_LIMITATIONS,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_water_artifacts(
    classifier_path: Path = WATER_CLASSIFIER_PATH,
    anomaly_path: Path = WATER_ANOMALY_PATH,
) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Safely load saved water classifier and anomaly detector artifacts."""
    clf = None
    anom = None
    if classifier_path.exists():
        try:
            clf = joblib.load(classifier_path)
        except Exception:
            clf = None
    if anomaly_path.exists():
        try:
            anom = joblib.load(anomaly_path)
        except Exception:
            anom = None
    return clf, anom


def predict_water_quality(
    features: Optional[Dict[str, Optional[float]]],
    clf_artifact: Optional[Dict[str, Any]] = None,
    anom_artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run potability classification + anomaly detection with graceful degradation."""
    if clf_artifact is None and anom_artifact is None:
        loaded_clf, loaded_anom = load_water_artifacts()
        clf_artifact = clf_artifact if clf_artifact is not None else loaded_clf
        anom_artifact = anom_artifact if anom_artifact is not None else loaded_anom

    if clf_artifact is None and anom_artifact is None:
        return {
            "available": False,
            "reason": "Water quality model artifacts are missing. Run train_all.py first.",
            "potability_prob": None,
            "is_anomaly": None,
        }

    if not features:
        return {
            "available": False,
            "reason": "Water chemistry inputs were not provided.",
            "potability_prob": None,
            "is_anomaly": None,
        }

    ref_artifact = clf_artifact or anom_artifact
    assert ref_artifact is not None
    feature_cols: List[str] = ref_artifact["feature_cols"]
    medians: Dict[str, float] = ref_artifact["feature_medians"]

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
            "reason": "All water chemistry input fields were blank.",
            "potability_prob": None,
            "is_anomaly": None,
        }

    X_df = pd.DataFrame([row], columns=feature_cols)

    result: Dict[str, Any] = {
        "available": True,
        "provided_count": provided_count,
        "imputed_features": imputed_cols,
        "partial_input": len(imputed_cols) > 0,
        "classifier_available": clf_artifact is not None,
        "anomaly_detector_available": anom_artifact is not None,
        "potability_prob": None,
        "predicted_potable": None,
        "classifier_name": None,
        "anomaly_score": None,
        "anomaly_percentile": None,
        "is_anomaly": None,
        "mildly_unusual": False,
    }

    if clf_artifact is not None:
        prob = float(clf_artifact["pipeline"].predict_proba(X_df)[0, 1])
        result["potability_prob"] = round(prob, 4)
        result["predicted_potable"] = bool(prob >= 0.5)
        result["classifier_name"] = clf_artifact["model_name"]

    if anom_artifact is not None:
        score = float(anom_artifact["pipeline"].decision_function(X_df)[0])
        is_anom = bool(anom_artifact["pipeline"].predict(X_df)[0] == -1)
        ref_scores = np.asarray(anom_artifact.get("train_scores_ref", []), dtype=float)
        percentile = float(np.searchsorted(ref_scores, score) / max(len(ref_scores), 1) * 100.0) if len(ref_scores) else 50.0
        p15 = float(anom_artifact["score_quantiles"]["p15"])

        result["anomaly_score"] = round(score, 4)
        result["anomaly_percentile"] = round(percentile, 1)
        result["is_anomaly"] = is_anom
        result["mildly_unusual"] = bool((not is_anom) and (score <= p15))

    return result


if __name__ == "__main__":
    summary = train_water_quality_models()
    print(f"Best Water Classifier: {summary['best_model']} -> {summary['best_metrics']}")
    print(f"Anomaly rate (test): {summary['anomaly_detection']['test_anomaly_rate_pct']}%")
