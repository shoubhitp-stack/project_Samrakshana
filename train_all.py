"""Master training script for Project Samrakshana.

Trains, evaluates, compares, and persists all three ML components:
1. Air Pollution Prediction (Regression)
2. Water Quality Classification & Anomaly Detection
3. Environmental Risk Pattern Clustering (KMeans + PCA)

Usage:
    python train_all.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.air_pollution import train_air_pollution_models
from src.config import (
    AIR_RAW_PATH,
    MODELS_DIR,
    RAW_DATA_DIR,
    WATER_RAW_PATH,
    ensure_directories,
)
from src.risk_clustering import train_risk_clustering
from src.water_quality import train_water_quality_models


def main() -> None:
    t0 = time.perf_counter()
    ensure_directories()

    if not AIR_RAW_PATH.exists() or not WATER_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Missing input datasets in {RAW_DATA_DIR}. "
            "Run `python scripts/generate_sample_data.py` first or place real CSVs there."
        )

    print("=" * 72)
    print("Project Samrakshana — Training All Environmental Intelligence Models")
    print("=" * 72)

    print("\n[1/3] Training Air Pollution Prediction models (Regression)...")
    air_report = train_air_pollution_models()
    print(
        f"      Best: {air_report['best_model']} | "
        f"RMSE={air_report['best_metrics']['rmse']} | "
        f"MAE={air_report['best_metrics']['mae']} | "
        f"R2={air_report['best_metrics']['r2']}"
    )

    print("\n[2/3] Training Water Quality Classifier + Isolation Forest...")
    water_report = train_water_quality_models()
    wm = water_report["best_metrics"]
    ad = water_report["anomaly_detection"]
    print(
        f"      Best Classifier: {water_report['best_model']} | "
        f"Acc={wm['accuracy']} | F1={wm['f1']} | ROC-AUC={wm['roc_auc']}"
    )
    print(
        f"      Anomaly Detector: IsolationForest | "
        f"Test Anomalies={ad['test_anomalies_flagged']} ({ad['test_anomaly_rate_pct']}%)"
    )

    print("\n[3/3] Training Environmental Risk Pattern Clustering (KMeans + PCA)...")
    cluster_report = train_risk_clustering()
    cm = cluster_report["best_metrics"]
    print(
        f"      Selected k={cluster_report['best_k']} | "
        f"Silhouette={cm['silhouette_score']} | "
        f"Davies-Bouldin={cm['davies_bouldin_index']}"
    )
    for prof in cluster_report["cluster_profiles"]:
        print(
            f"        - {prof['cluster_name']}: n={prof['sample_count']} "
            f"({prof['sample_pct']}%), severity={prof['severity_score']}"
        )

    manifest_path = RAW_DATA_DIR / ".sample_data_manifest.json"
    is_synthetic = manifest_path.exists()
    summary = {
        "completed_in_seconds": round(time.perf_counter() - t0, 2),
        "using_synthetic_fallback_data": is_synthetic,
        "air_best_model": air_report["best_model"],
        "air_best_metrics": air_report["best_metrics"],
        "water_best_model": water_report["best_model"],
        "water_best_metrics": water_report["best_metrics"],
        "cluster_best_k": cluster_report["best_k"],
        "cluster_best_metrics": cluster_report["best_metrics"],
    }
    (MODELS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"All artifacts & reports saved to: {MODELS_DIR}")
    print(f"Total runtime: {summary['completed_in_seconds']}s")
    if is_synthetic:
        print("NOTE: Trained on synthetic fallback CSVs. Drop real CSVs into data/raw/ to retrain.")
    print("=" * 72)


if __name__ == "__main__":
    main()
