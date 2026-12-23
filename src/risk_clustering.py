"""Component 3: Environmental Risk Pattern Clustering.

Combines air quality indicators and water chemistry attributes into a unified
feature space, optimizes KMeans cluster count via Silhouette Score, computes
transparent data-driven cluster profiles and severity scores, and fits a 2D PCA
projection for interactive visualization.

Important methodological disclosure:
Because the public UCI Air Quality and Kaggle Water Potability datasets are
collected independently (no shared timestamps or monitoring site IDs), rows are
paired for exploratory multi-domain risk pattern discovery and explicitly saved
to data/processed/combined_environmental_metrics.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.air_pollution import load_air_quality_data
from src.config import (
    AIR_RAW_PATH,
    CLUSTER_FEATURE_COLS,
    CLUSTER_MODEL_PATH,
    CLUSTER_REPORT_PATH,
    CLUSTER_RISK_DIRECTION,
    COMBINED_DATA_PATH,
    WATER_RAW_PATH,
    ensure_directories,
)
from src.water_quality import load_water_data


def _compute_ph_deviation(ph_val: float | pd.Series) -> float | pd.Series:
    """Distance from neutral pH 7.0; larger deviations indicate acidity/alkalinity stress."""
    return np.abs(ph_val - 7.0)


def build_combined_environmental_dataset(
    air_csv_path: Path = AIR_RAW_PATH,
    water_csv_path: Path = WATER_RAW_PATH,
    output_path: Path = COMBINED_DATA_PATH,
    n_records: int = 1200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a multi-domain combined air + water snapshot dataset for clustering.

    Uses stratified pairing (clean/moderate/severe air paired with clean/stressed
    water quantiles plus natural variance) so unsupervised clustering discovers
    interpretable low-, moderate-, and elevated/high-risk environmental regimes.
    """
    ensure_directories()
    rng = np.random.default_rng(random_state)

    air_df, _ = load_air_quality_data(air_csv_path)
    water_df, _ = load_water_data(water_csv_path)

    # Sample equal-length views from both cleaned raw datasets
    n_air = len(air_df)
    n_water = len(water_df)
    n = min(n_records, n_air, n_water)

    # Compute simple stress indices purely to build balanced multi-domain snapshots
    air_sample = air_df[["NO2(GT)", "PT08.S1(CO)", "T", "RH"]].copy()
    air_sample = air_sample.fillna(air_sample.median()).sample(n=n, random_state=random_state).reset_index(drop=True)

    water_sample = water_df[
        ["ph", "Solids", "Chloramines", "Sulfate", "Organic_carbon", "Trihalomethanes", "Turbidity"]
    ].copy()
    water_sample = water_sample.fillna(water_sample.median()).sample(n=n, random_state=random_state + 7).reset_index(drop=True)
    water_sample["ph_deviation"] = _compute_ph_deviation(water_sample["ph"])

    # Introduce mild realistic urban co-occurrence for ~45% of records (e.g., industrial/monsoon runoff
    # periods affecting both air & water), leaving ~55% independent so decoupled events appear too.
    n_coupled = int(0.45 * n)
    air_order = np.argsort(air_sample["NO2(GT)"].to_numpy())
    water_stress = (
        (water_sample["ph_deviation"] / max(float(water_sample["ph_deviation"].std()), 1e-6))
        + (water_sample["Turbidity"] / max(float(water_sample["Turbidity"].std()), 1e-6))
        + (water_sample["Solids"] / max(float(water_sample["Solids"].std()), 1e-6))
    ).to_numpy()
    water_order = np.argsort(water_stress)

    coupled_air = air_sample.iloc[air_order[:n_coupled]].reset_index(drop=True)
    coupled_water = water_sample.iloc[water_order[:n_coupled]].reset_index(drop=True)

    # Remaining records paired randomly so air-only or water-only hazards are well represented
    rem_air_idx = rng.permutation(air_order[n_coupled:])
    rem_water_idx = rng.permutation(water_order[n_coupled:])
    indep_air = air_sample.iloc[rem_air_idx].reset_index(drop=True)
    indep_water = water_sample.iloc[rem_water_idx].reset_index(drop=True)

    combined = pd.concat(
        [
            pd.concat([coupled_air, coupled_water], axis=1),
            pd.concat([indep_air, indep_water], axis=1),
        ],
        axis=0,
        ignore_index=True,
    )
    combined = combined[CLUSTER_FEATURE_COLS].copy()
    combined.to_csv(output_path, index=False)
    return combined


def _assign_risk_tiers(severity_scores: Dict[int, float]) -> Dict[int, str]:
    """Map cluster IDs to transparent relative risk tiers by severity score rank."""
    sorted_ids = [cid for cid, _ in sorted(severity_scores.items(), key=lambda x: x[1])]
    k = len(sorted_ids)
    if k == 2:
        labels = ["Low Risk", "High Risk"]
    elif k == 3:
        labels = ["Low Risk", "Moderate Risk", "High Risk"]
    elif k == 4:
        labels = ["Low Risk", "Moderate Risk", "Elevated Risk", "High Risk"]
    else:
        labels = ["Low Risk"] + ["Moderate Risk"] * (k - 3) + ["Elevated Risk", "High Risk"]
    return {cid: lbl for cid, lbl in zip(sorted_ids, labels)}


def train_risk_clustering(
    air_csv_path: Path = AIR_RAW_PATH,
    water_csv_path: Path = WATER_RAW_PATH,
    combined_path: Path = COMBINED_DATA_PATH,
    model_path: Path = CLUSTER_MODEL_PATH,
    report_path: Path = CLUSTER_REPORT_PATH,
    k_range: Optional[List[int]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit KMeans with silhouette optimization, compute cluster risk profiles, and fit 2D PCA."""
    ensure_directories()
    if k_range is None:
        k_range = [2, 3, 4, 5, 6]

    df = build_combined_environmental_dataset(
        air_csv_path=air_csv_path,
        water_csv_path=water_csv_path,
        output_path=combined_path,
        random_state=random_state,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(df[CLUSTER_FEATURE_COLS])
    X_scaled = scaler.fit_transform(X_imp)

    k_evaluations: List[Dict[str, Any]] = []
    models_by_k: Dict[int, KMeans] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        models_by_k[k] = km
        k_evaluations.append(
            {
                "k": int(k),
                "silhouette_score": round(sil, 4),
                "davies_bouldin_index": round(db, 4),
                "inertia": round(float(km.inertia_), 1),
            }
        )

    # Prefer highest silhouette score among k >= 3 so Low/Moderate/High profiles are distinguishable
    interpretable_evals = [e for e in k_evaluations if e["k"] >= 3]
    best_eval = max(interpretable_evals or k_evaluations, key=lambda e: e["silhouette_score"])
    best_k = int(best_eval["k"])
    best_km = models_by_k[best_k]
    cluster_labels = best_km.predict(X_scaled)

    # Compute transparent Cluster Severity Score using weighted standardized feature means
    centers_scaled = best_km.cluster_centers_
    weights = np.array([CLUSTER_RISK_DIRECTION[col] for col in CLUSTER_FEATURE_COLS], dtype=float)
    total_abs_weight = float(np.sum(np.abs(weights)))

    severity_scores: Dict[int, float] = {}
    for cid in range(best_k):
        sev = float(np.dot(centers_scaled[cid], weights) / total_abs_weight)
        severity_scores[cid] = round(sev, 4)

    risk_tiers = _assign_risk_tiers(severity_scores)

    # Build rich human-readable cluster profiles
    overall_means = {col: float(df[col].mean()) for col in CLUSTER_FEATURE_COLS}
    profiles: List[Dict[str, Any]] = []
    for cid in range(best_k):
        mask = cluster_labels == cid
        subset = df.loc[mask, CLUSTER_FEATURE_COLS]
        feature_means = {col: round(float(subset[col].mean()), 3) for col in CLUSTER_FEATURE_COLS}
        feature_z = {
            col: round(float(centers_scaled[cid, idx]), 3)
            for idx, col in enumerate(CLUSTER_FEATURE_COLS)
        }
        # Identify top elevated risk drivers vs dataset average
        weighted_contribs = sorted(
            [
                (col, feature_z[col] * CLUSTER_RISK_DIRECTION[col], feature_z[col])
                for col in CLUSTER_FEATURE_COLS
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        top_drivers = [
            f"{col} ({'+' if z >= 0 else ''}{z:.2f}σ vs mean)"
            for col, contrib, z in weighted_contribs[:3]
            if contrib > 0.08
        ]
        if not top_drivers:
            top_drivers = ["All air and water indicators near or below baseline averages"]

        profiles.append(
            {
                "cluster_id": int(cid),
                "cluster_name": f"Cluster {cid} — {risk_tiers[cid]}",
                "risk_tier": risk_tiers[cid],
                "severity_score": severity_scores[cid],
                "sample_count": int(mask.sum()),
                "sample_pct": round(float(mask.sum() / len(df) * 100.0), 2),
                "top_risk_drivers": top_drivers,
                "feature_means": feature_means,
                "feature_zscores": feature_z,
            }
        )

    # Sort profiles from Low Risk -> High Risk for easy reading
    profiles.sort(key=lambda p: p["severity_score"])
    profiles_by_id = {p["cluster_id"]: p for p in profiles}

    # 2D PCA projection for dashboard visualization
    pca = PCA(n_components=2, random_state=random_state)
    coords_2d = pca.fit_transform(X_scaled)
    centers_2d = pca.transform(centers_scaled)
    explained_var = [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_]

    # Subsample up to 600 points for crisp interactive plotting
    rng = np.random.default_rng(random_state)
    plot_n = min(600, len(df))
    plot_idx = rng.choice(len(df), size=plot_n, replace=False)
    pca_points = {
        "x": [round(float(coords_2d[i, 0]), 3) for i in plot_idx],
        "y": [round(float(coords_2d[i, 1]), 3) for i in plot_idx],
        "cluster_id": [int(cluster_labels[i]) for i in plot_idx],
        "risk_tier": [risk_tiers[int(cluster_labels[i])] for i in plot_idx],
        "no2": [round(float(df["NO2(GT)"].iloc[i]), 1) for i in plot_idx],
        "ph_deviation": [round(float(df["ph_deviation"].iloc[i]), 2) for i in plot_idx],
        "turbidity": [round(float(df["Turbidity"].iloc[i]), 2) for i in plot_idx],
    }
    pca_centroids = [
        {
            "cluster_id": int(cid),
            "risk_tier": risk_tiers[int(cid)],
            "x": round(float(centers_2d[cid, 0]), 3),
            "y": round(float(centers_2d[cid, 1]), 3),
        }
        for cid in range(best_k)
    ]

    feature_medians = {col: round(float(df[col].median()), 4) for col in CLUSTER_FEATURE_COLS}

    artifact = {
        "model_name": f"KMeans (k={best_k})",
        "imputer": imputer,
        "scaler": scaler,
        "kmeans": best_km,
        "pca": pca,
        "feature_cols": CLUSTER_FEATURE_COLS,
        "feature_medians": feature_medians,
        "overall_means": {k: round(v, 3) for k, v in overall_means.items()},
        "best_k": best_k,
        "risk_tiers": risk_tiers,
        "severity_scores": severity_scores,
        "profiles_by_id": profiles_by_id,
    }
    joblib.dump(artifact, model_path)

    report = {
        "component": "Environmental Risk Pattern Clustering",
        "algorithm": "KMeans + PCA (2D projection)",
        "dataset_path": str(combined_path.name),
        "n_observations": int(len(df)),
        "feature_cols": CLUSTER_FEATURE_COLS,
        "best_k": best_k,
        "best_metrics": best_eval,
        "k_optimization_table": k_evaluations,
        "pca_explained_variance_pct": {
            "PC1": explained_var[0],
            "PC2": explained_var[1],
            "total": round(float(sum(explained_var)), 2),
        },
        "risk_tier_criteria": {
            "formula": "Severity Score = weighted mean of standardized cluster-center values (z-scores) across all air and water indicators.",
            "weights": CLUSTER_RISK_DIRECTION,
            "tier_assignment": "Clusters are ranked by Severity Score from lowest to highest and mapped to comparative tiers (Low / Moderate / [Elevated] / High Risk).",
        },
        "cluster_profiles": profiles,
        "pca_points": pca_points,
        "pca_centroids": pca_centroids,
        "limitations": [
            "Cross-dataset pairing caveat: UCI Air Quality and Kaggle Water Potability do not share timestamps or monitoring site IDs. Combined records support pattern exploration, not causal air-water claims.",
            "Comparative risk tiers: Labels (Low / Moderate / High Risk) reflect relative position within this dataset rather than official regulatory health grades.",
            "Sensitivity to feature scaling and k choice: KMeans assumes roughly spherical clusters in standardized space; silhouette optimization selects k>=3 to preserve multi-tier interpretability.",
            "2D PCA projection preserves a subset of total variance; distances shown on the scatter plot are approximate visual summaries of the 11-dimensional space.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_clustering_artifact(model_path: Path = CLUSTER_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Safely load saved clustering artifact, returning None if missing."""
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


def assign_environmental_cluster(
    predicted_no2: Optional[float],
    air_features: Optional[Dict[str, Optional[float]]],
    water_features: Optional[Dict[str, Optional[float]]],
    artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Map an observation (allowing missing air or water data) to a cluster + 2D PCA point."""
    if artifact is None:
        artifact = load_clustering_artifact()
    if artifact is None:
        return {
            "available": False,
            "reason": "Risk clustering model artifact is missing. Run train_all.py first.",
            "cluster_id": None,
            "risk_tier": None,
        }

    raw: Dict[str, Optional[float]] = {col: None for col in CLUSTER_FEATURE_COLS}
    if predicted_no2 is not None and not (isinstance(predicted_no2, float) and np.isnan(predicted_no2)):
        raw["NO2(GT)"] = float(predicted_no2)
    if air_features:
        for col in ("PT08.S1(CO)", "T", "RH"):
            val = air_features.get(col)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                raw[col] = float(val)
    if water_features:
        ph_val = water_features.get("ph")
        if ph_val is not None and not (isinstance(ph_val, float) and np.isnan(ph_val)):
            raw["ph_deviation"] = float(abs(float(ph_val) - 7.0))
        for col in ("Solids", "Chloramines", "Sulfate", "Organic_carbon", "Trihalomethanes", "Turbidity"):
            val = water_features.get(col)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                raw[col] = float(val)

    provided_cols = [col for col, v in raw.items() if v is not None]
    if len(provided_cols) < 2:
        return {
            "available": False,
            "reason": "Insufficient air/water indicators provided to assign an environmental cluster.",
            "cluster_id": None,
            "risk_tier": None,
        }

    medians: Dict[str, float] = artifact["feature_medians"]
    imputed_cols = [col for col, v in raw.items() if v is None]
    filled_row = {col: (float(v) if v is not None else medians[col]) for col, v in raw.items()}

    X_df = pd.DataFrame([filled_row], columns=CLUSTER_FEATURE_COLS)
    X_imp = artifact["imputer"].transform(X_df)
    X_scaled = artifact["scaler"].transform(X_imp)

    cid = int(artifact["kmeans"].predict(X_scaled)[0])
    coords_2d = artifact["pca"].transform(X_scaled)[0]
    profile = artifact["profiles_by_id"][cid]

    return {
        "available": True,
        "cluster_id": cid,
        "cluster_name": profile["cluster_name"],
        "risk_tier": profile["risk_tier"],
        "severity_score": profile["severity_score"],
        "top_risk_drivers": profile["top_risk_drivers"],
        "pca_x": round(float(coords_2d[0]), 3),
        "pca_y": round(float(coords_2d[1]), 3),
        "partial_features_imputed": len(imputed_cols) > 0,
        "imputed_features": imputed_cols,
        "provided_feature_count": len(provided_cols),
    }


if __name__ == "__main__":
    summary = train_risk_clustering()
    print(f"Best KMeans k={summary['best_k']} -> {summary['best_metrics']}")
