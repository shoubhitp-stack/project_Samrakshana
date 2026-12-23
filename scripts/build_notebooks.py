"""Generate 4 self-contained, demo-ready Jupyter notebooks for Project Samrakshana.

Outputs:
    notebooks/Member_1_Air_Pollution_Prediction.ipynb
    notebooks/Member_2_Water_Quality_and_Anomaly_Detection.ipynb
    notebooks/Member_3_Environmental_Risk_Clustering.ipynb
    notebooks/Member_4_Integrated_Risk_Intelligence.ipynb

Usage:
    python scripts/build_notebooks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.water_quality import WATER_LIMITATIONS

NB_DIR = BASE_DIR / "notebooks"


def _lines(text: str) -> List[str]:
    stripped = text.strip("\n")
    parts = stripped.splitlines()
    return [line + "\n" for line in parts[:-1]] + ([parts[-1]] if parts else [])


def md(text: str) -> Dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def make_nb(cells: List[Dict]) -> Dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_member_1() -> Dict:
    return make_nb([
        md("""
# Member 1 — Air Pollution Prediction (Regression)
**Project Samrakshana: Integrated Community Environmental Risk Intelligence**

**Goal:** Predict hourly `NO2(GT)` concentration (µg/m³) using low-cost metal-oxide sensor channels (`PT08.S1`–`S5`), meteorology (`T`, `RH`, `AH`), and calendar features — while preventing target leakage and temporal autocorrelation leakage.
"""),
        code("""
import sys
from pathlib import Path

# Resolve project root whether launched from repo root or notebooks/
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.air_pollution import load_air_quality_data, load_air_artifact, predict_no2
from src.config import AIR_FEATURE_COLS, AIR_TARGET_COL, PRESET_SCENARIOS

print(f"Project root: {ROOT}")
"""),
        md("## 1. Load & Clean UCI Air Quality Dataset\nAuto-detects `;` vs `,` delimiter, comma decimals, and converts `-200` sentinel values to `NaN`."),
        code("""
df, meta = load_air_quality_data()
print(f"Raw rows   : {meta['raw_rows']:,}")
print(f"Clean rows : {meta['clean_rows']:,}  (dropped {meta['dropped_rows']:,})")
print(f"Date range : {meta['date_range']['start']}  →  {meta['date_range']['end']}")
print(f"Target NO2 : mean={meta['target_stats']['mean']}, median={meta['target_stats']['median']}, max={meta['target_stats']['max']} µg/m³")

df[["timestamp"] + AIR_FEATURE_COLS[:5] + [AIR_TARGET_COL]].head()
"""),
        md("## 2. Exploratory Analysis — Missingness & Diurnal Cycle"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Missingness bar chart
miss = pd.Series(meta["missing_pct_before_clean"]).sort_values()
miss.plot(kind="barh", color="#0F766E", ax=axes[0], title="Missing Values Before Cleaning (%)")
axes[0].set_xlabel("% Missing (-200 sentinel)")

# Average NO2 by hour of day (shows rush-hour traffic peaks)
hourly = df.groupby("hour")[AIR_TARGET_COL].mean()
hourly.plot(kind="line", marker="o", color="#0284C7", linewidth=2.2, ax=axes[1], title="Average NO₂(GT) by Hour of Day")
axes[1].axhline(100, color="#D97706", linestyle="--", label="High band (100 µg/m³)")
axes[1].set_xlabel("Hour of Day")
axes[1].set_ylabel("NO₂ (µg/m³)")
axes[1].legend()

plt.tight_layout()
plt.show()
"""),
        md("""
## 3. Leakage Prevention & Chronological 80/20 Split
- **Excluded reference analyzers:** `CO(GT)`, `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)` are intentionally dropped to mirror real low-cost sensor stations.
- **Chronological split:** Trains on the earlier 80% of hours and evaluates on the **future 20%** so time-series autocorrelation cannot inflate scores.
"""),
        code("""
X = df[AIR_FEATURE_COLS].copy()
y = df[AIR_TARGET_COL].astype(float).copy()

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
ts_test = df["timestamp"].iloc[split_idx:]

print(f"Train rows: {len(X_train):,}  |  Test rows (future holdout): {len(X_test):,}")
"""),
        md("## 4. Train & Compare 3 Regression Models"),
        code("""
models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]),
    "Random Forest Regressor": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=220, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)),
    ]),
    "XGBoost Regressor": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42, verbosity=0)),
    ]),
}

results = []
preds_map = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = np.clip(pipe.predict(X_test), 0, None)
    preds_map[name] = preds
    results.append({
        "Model": name,
        "RMSE (µg/m³)": round(float(np.sqrt(mean_squared_error(y_test, preds))), 3),
        "MAE (µg/m³)": round(float(mean_absolute_error(y_test, preds)), 3),
        "R²": round(float(r2_score(y_test, preds)), 4),
    })

comp_df = pd.DataFrame(results).sort_values("RMSE (µg/m³)").reset_index(drop=True)
display(comp_df)
best_name = comp_df.iloc[0]["Model"]
print(f"\\nBest model: {best_name}")
"""),
        md("## 5. Visualize Holdout Predictions & Feature Importance"),
        code("""
best_preds = preds_map[best_name]
best_pipe = models[best_name]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))

# Actual vs Predicted timeline (first 160 test hours)
n_plot = min(160, len(y_test))
axes[0].plot(ts_test.iloc[:n_plot], y_test.iloc[:n_plot], label="Actual NO₂", color="#0F172A", linewidth=1.6)
axes[0].plot(ts_test.iloc[:n_plot], best_preds[:n_plot], label=f"Predicted ({best_name})", color="#0F766E", linestyle="--", linewidth=1.8)
axes[0].axhline(200, color="#DC2626", linestyle=":", label="WHO 1-hr guideline (200)")
axes[0].set_title("Actual vs Predicted NO₂ (Future Holdout)")
axes[0].set_ylabel("NO₂ (µg/m³)")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend()

# Feature importances
est = best_pipe.named_steps["model"]
imp = pd.Series(est.feature_importances_, index=AIR_FEATURE_COLS).sort_values()
imp.plot(kind="barh", color="#0F766E", ax=axes[1], title=f"Feature Importances — {best_name}")
axes[1].set_xlabel("Relative Importance")

plt.tight_layout()
plt.show()
"""),
        md("## 6. Live Single-Observation Prediction Demo (Saved Artifact)"),
        code("""
artifact = load_air_artifact()
for scenario in ["Normal Day", "High Smog Event"]:
    out = predict_no2(PRESET_SCENARIOS[scenario]["air"], artifact=artifact)
    print(f"[{scenario:16s}]  Predicted NO₂ = {out['predicted_no2']:6.2f} µg/m³  |  ±1 RMSE band = {out['estimated_interval']}")
"""),
    ])


def build_member_2() -> Dict:
    return make_nb([
        md("""
# Member 2 — Water Quality Classification & Anomaly Detection
**Project Samrakshana: Integrated Community Environmental Risk Intelligence**

**Dual Task:**
1. **Supervised Classification:** Predict `Potability` (0/1) from 9 physicochemical parameters while handling missing values cleanly.
2. **Unsupervised Anomaly Detection (`IsolationForest`):** Flag unusual chemical profiles **without labels** to protect against label noise and novel contamination spikes.
"""),
        code("""
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import PRESET_SCENARIOS, WATER_FEATURE_COLS, WATER_TARGET_COL
from src.water_quality import WATER_LIMITATIONS, load_water_artifacts, load_water_data, predict_water_quality
"""),
        md("## 1. Load & Inspect Kaggle Water Potability Dataset"),
        code("""
df, meta = load_water_data()
print(f"Total samples : {meta['total_rows']:,}")
print(f"Class balance : {meta['class_distribution']['potable_1']:,} Potable ({meta['class_distribution']['potable_pct']}%)  |  {meta['class_distribution']['non_potable_0']:,} Non-Potable")
df.head()
"""),
        md("## 2. EDA — Missing Values & Class Imbalance"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))

miss = pd.Series(meta["missing_pct"]).sort_values()
miss.plot(kind="barh", color="#0284C7", ax=axes[0], title="Missing Parameters (%)")
axes[0].set_xlabel("% Missing (handled via median imputation)")

counts = df[WATER_TARGET_COL].value_counts().sort_index()
axes[1].bar(["Non-Potable (0)", "Potable (1)"], counts.values, color=["#DC2626", "#16A34A"])
axes[1].set_title("Class Distribution (Imbalanced ~61% / ~39%)")
axes[1].set_ylabel("Samples")

plt.tight_layout()
plt.show()
"""),
        md("## 3. Stratified Split & Compare 4 Classifiers (Median Imputation Inside Pipelines)"),
        code("""
X = df[WATER_FEATURE_COLS].copy()
y = df[WATER_TARGET_COL].copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
spw = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

classifiers = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=260, max_depth=12, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(n_estimators=180, max_depth=3, learning_rate=0.05, random_state=42)),
    ]),
    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(n_estimators=220, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=spw, eval_metric="logloss", random_state=42, verbosity=0)),
    ]),
}

rows, roc_curves, fitted = [], {}, {}
for name, pipe in classifiers.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    roc_curves[name] = roc_curve(y_test, probs)
    rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
    })

res_df = pd.DataFrame(rows).sort_values(["ROC-AUC", "F1"], ascending=False).reset_index(drop=True)
display(res_df)
best_clf_name = res_df.iloc[0]["Model"]
"""),
        md("## 4. ROC Curves & Confusion Matrix"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", label="Random (0.50)")
for name, (fpr, tpr, _) in roc_curves.items():
    auc = res_df.loc[res_df["Model"] == name, "ROC-AUC"].values[0]
    axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} ({auc:.3f})")
axes[0].set_title("ROC Curves — Water Potability Classifiers")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=9)

cm = confusion_matrix(y_test, fitted[best_clf_name].predict(X_test))
ConfusionMatrixDisplay(cm, display_labels=["Non-Potable", "Potable"]).plot(ax=axes[1], cmap="GnBu", colorbar=False)
axes[1].set_title(f"Confusion Matrix — {best_clf_name}")

plt.tight_layout()
plt.show()
"""),
        md("## 5. Unsupervised Anomaly Detection — Isolation Forest (No Labels Used!)"),
        code("""
anom_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("detector", IsolationForest(n_estimators=250, contamination=0.06, random_state=42, n_jobs=-1)),
])
anom_pipe.fit(X_train)  # NOTE: y_train is intentionally NOT passed!

train_scores = anom_pipe.decision_function(X_train)
test_scores = anom_pipe.decision_function(X_test)
test_flags = anom_pipe.predict(X_test) == -1

print(f"Test anomalies flagged        : {int(test_flags.sum())} / {len(X_test)} ({test_flags.mean()*100:.2f}%)")
print(f"Overlap with Non-Potable (0)  : {int((test_flags & (y_test.to_numpy() == 0)).sum())} / {int(test_flags.sum())}")

plt.figure(figsize=(10, 3.8))
plt.hist(train_scores[train_scores >= 0], bins=25, color="#0F766E", alpha=0.85, label="Normal samples")
plt.hist(train_scores[train_scores < 0], bins=12, color="#DC2626", alpha=0.85, label="Flagged anomalies")
plt.axvline(0.0, color="#B91C1C", linestyle="--", linewidth=2, label="Anomaly cutoff (0.0)")
plt.title("Isolation Forest Normality Score Distribution (Training Set)")
plt.xlabel("Decision Score (negative = anomalous)")
plt.ylabel("Count")
plt.legend()
plt.show()
"""),
        md("## 6. Live Demo: Clean Sample vs Water Contamination Alert (Saved Artifacts)"),
        code("""
clf_art, anom_art = load_water_artifacts()
for scenario in ["Normal Day", "Water Contamination Alert"]:
    out = predict_water_quality(PRESET_SCENARIOS[scenario]["water"], clf_art, anom_art)
    print(f"[{scenario:25s}]  P(Potable)={out['potability_prob']*100:5.1f}%  |  Anomaly={str(out['is_anomaly']):5s}  |  Normality pct={out['anomaly_percentile']}%")

print("\\n--- Partial Input Test (missing ph & Sulfate) ---")
partial = dict(PRESET_SCENARIOS["Normal Day"]["water"])
partial["ph"] = None
partial["Sulfate"] = None
out_p = predict_water_quality(partial, clf_art, anom_art)
print(f"Imputed: {out_p['imputed_features']}  |  P(Potable)={out_p['potability_prob']*100:.1f}%  |  Anomaly={out_p['is_anomaly']}")
"""),
        md("## 7. Critical Label Limitations & Why Anomaly Detection Matters\n" + "\n".join(f"- {lim}" for lim in WATER_LIMITATIONS)),
    ])


def build_member_3() -> Dict:
    return make_nb([
        md("""
# Member 3 — Environmental Risk Pattern Clustering (K-Means + PCA)
**Project Samrakshana: Integrated Community Environmental Risk Intelligence**

**Goal:** Combine air and water indicators into a unified standardized space, optimize `k` via **Silhouette Score**, derive transparent **Severity Scores** to label comparatively higher-risk clusters, and visualize patterns in **2D PCA**.

> **Methodological Caveat:** UCI Air Quality and Kaggle Water Potability come from independent sources with no shared timestamps or site IDs. Combined rows support exploratory multi-domain pattern discovery — not causal air-to-water claims.
"""),
        code("""
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CLUSTER_FEATURE_COLS, CLUSTER_RISK_DIRECTION, PRESET_SCENARIOS
from src.risk_clustering import (
    _assign_risk_tiers,
    assign_environmental_cluster,
    build_combined_environmental_dataset,
    load_clustering_artifact,
)
"""),
        md("## 1. Build Combined Multi-Domain Environmental Snapshot Dataset"),
        code("""
df = build_combined_environmental_dataset()
print(f"Combined shape: {df.shape}")
df.describe().T[["mean", "std", "min", "50%", "max"]].round(2)
"""),
        md("## 2. Standardize & Optimize Cluster Count (k = 2..6)"),
        code("""
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(imputer.fit_transform(df[CLUSTER_FEATURE_COLS]))

evals, models_k = [], {}
for k in [2, 3, 4, 5, 6]:
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    models_k[k] = km
    evals.append({
        "k": k,
        "Silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        "Davies-Bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
        "Inertia": round(float(km.inertia_), 1),
    })

eval_df = pd.DataFrame(evals)
display(eval_df)

best_k = int(eval_df[eval_df["k"] >= 3].sort_values("Silhouette", ascending=False).iloc[0]["k"])
print(f"Selected optimal k >= 3: k = {best_k}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot(eval_df["k"], eval_df["Silhouette"], marker="o", color="#0F766E", linewidth=2.2)
axes[0].axvline(best_k, color="#D97706", linestyle="--", label=f"Selected k={best_k}")
axes[0].set_title("Silhouette Score (Higher is Better)")
axes[0].set_xlabel("k"); axes[0].legend()

axes[1].plot(eval_df["k"], eval_df["Inertia"], marker="s", color="#0284C7", linewidth=2.2)
axes[1].set_title("Elbow Curve (Inertia)")
axes[1].set_xlabel("k")
plt.tight_layout(); plt.show()
"""),
        md("## 3. Transparent Cluster Severity Scoring & Risk Profiles"),
        code("""
best_km = models_k[best_k]
labels = best_km.predict(X_scaled)
weights = np.array([CLUSTER_RISK_DIRECTION[c] for c in CLUSTER_FEATURE_COLS], dtype=float)
sev_scores = {
    cid: round(float(np.dot(best_km.cluster_centers_[cid], weights) / np.sum(np.abs(weights))), 4)
    for cid in range(best_k)
}
tiers = _assign_risk_tiers(sev_scores)

df_prof = df.copy()
df_prof["cluster"] = labels
summary = df_prof.groupby("cluster")[CLUSTER_FEATURE_COLS].mean().round(2)
summary.insert(0, "Risk Tier", [tiers[c] for c in summary.index])
summary.insert(1, "Severity Score", [sev_scores[c] for c in summary.index])
summary.insert(2, "Samples", df_prof["cluster"].value_counts().sort_index().values)
display(summary.sort_values("Severity Score"))
"""),
        md("## 4. 2D PCA Risk Landscape Visualization"),
        code("""
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
centers_2d = pca.transform(best_km.cluster_centers_)
print(f"Explained variance: PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%")

color_map = {"Low Risk": "#16A34A", "Moderate Risk": "#D97706", "Elevated Risk": "#EA580C", "High Risk": "#DC2626"}

plt.figure(figsize=(10.5, 6))
for cid in sorted(tiers, key=lambda c: sev_scores[c]):
    mask = labels == cid
    tier = tiers[cid]
    plt.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.6, color=color_map.get(tier, "#64748B"), label=f"C{cid} — {tier} (n={mask.sum()})")
    plt.scatter(centers_2d[cid, 0], centers_2d[cid, 1], s=140, marker="D", color="#0F172A", edgecolor="white", linewidth=1.4, zorder=5)

plt.title(f"2D PCA Projection of Environmental Risk Clusters (k={best_k})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend(loc="best", fontsize=9)
plt.grid(alpha=0.2)
plt.show()
"""),
        md("## 5. Live Cluster Assignment Demo (Saved Artifact)"),
        code("""
cluster_art = load_clustering_artifact()
demo_cases = [
    ("Normal Day", 28.0),
    ("High Smog Event", 220.0),
    ("Water Contamination Alert", 60.0),
    ("Missing Sensor Data", 148.0),
]
for name, no2 in demo_cases:
    p = PRESET_SCENARIOS[name]
    out = assign_environmental_cluster(
        predicted_no2=no2,
        air_features=p["air"] if p["air_enabled"] else None,
        water_features=p["water"] if p["water_enabled"] else None,
        artifact=cluster_art,
    )
    print(f"[{name:25s}]  →  Cluster {out['cluster_id']} ({out['risk_tier']})  |  Imputed={out['partial_features_imputed']}  |  Top driver: {out['top_risk_drivers'][0]}")
"""),
    ])


def build_member_4() -> Dict:
    return make_nb([
        md("""
# Member 4 — Integrated Community Risk Intelligence & Explainable Rule Engine
**Project Samrakshana: Integrated Community Environmental Risk Intelligence**

**Goal:** Load all three independently trained `.joblib` ML components, fuse them via a **transparent 100-point rule engine**, show exact evidence rules triggered, gracefully handle missing/offline sensors, and run counterfactual "What-If" intervention analysis.
"""),
        code("""
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib.pyplot as plt

from src.air_pollution import load_air_artifact, predict_no2
from src.config import PRESET_SCENARIOS
from src.risk_clustering import assign_environmental_cluster, load_clustering_artifact
from src.risk_engine import evaluate_community_risk
from src.water_quality import load_water_artifacts, predict_water_quality

air_art = load_air_artifact()
water_clf, water_anom = load_water_artifacts()
cluster_art = load_clustering_artifact()

print("Artifacts loaded:", {
    "air": air_art is not None,
    "water_clf": water_clf is not None,
    "water_anom": water_anom is not None,
    "cluster": cluster_art is not None,
})
"""),
        md("""
## 1. Transparent Weight Budget (100 Total Points)
- **Air Pollution Prediction (max 40 pts):** `<40` → 0 · `40–99` → 12 · `100–199` → 26 · `≥200` (WHO 1-hr) → 40
- **Water Quality Classifier (max 24 pts):** `≥65%` → 0 · `45–64%` → 10 · `30–44%` → 18 · `<30%` → 24
- **Isolation Forest Anomaly (max 16 pts):** Normal → 0 · Unusual (bottom 15%) → 6 · Anomaly → 16
- **Environmental Risk Cluster (max 20 pts):** Low → 0 · Moderate → 10 · Elevated → 15 · High → 20
- **Safety Floor Overrides:** Severe NO₂ (`≥200`) OR low potability (`<35%`) + Anomaly → minimum **High Risk**.
"""),
        code("""
def run_full_pipeline(air_enabled=True, water_enabled=True, air_feats=None, water_feats=None):
    air_res = predict_no2(air_feats if air_enabled else None, artifact=air_art)
    water_res = predict_water_quality(water_feats if water_enabled else None, water_clf, water_anom)
    cluster_res = assign_environmental_cluster(
        predicted_no2=air_res.get("predicted_no2") if air_res.get("available") else None,
        air_features=air_feats if air_enabled else None,
        water_features=water_feats if water_enabled else None,
        artifact=cluster_art,
    )
    summary = evaluate_community_risk(air_res, water_res, cluster_res)
    return summary, air_res, water_res, cluster_res
"""),
        md("## 2. Run All 4 Preset Scenarios + Both-Sensors-Offline Failure Mode"),
        code("""
overview_rows = []
scenario_outputs = {}

for name, cfg in PRESET_SCENARIOS.items():
    s, a, w, c = run_full_pipeline(cfg["air_enabled"], cfg["water_enabled"], cfg["air"], cfg["water"])
    scenario_outputs[name] = (s, a, w, c)
    overview_rows.append({
        "Scenario": name,
        "Risk Level": s.risk_level,
        "Score (0-100)": s.risk_score,
        "Confidence": s.confidence_level,
        "Coverage": f"{len(s.available_components)}/3 ({s.coverage_pct:.0f}%)",
        "Safety Override": s.safety_override_applied,
        "NO2 (µg/m³)": a.get("predicted_no2"),
        "P(Potable)": w.get("potability_prob"),
        "Anomaly": w.get("is_anomaly"),
    })

# Add total failure test (all sensors offline)
s_off, a_off, w_off, c_off = run_full_pipeline(False, False, None, None)
scenario_outputs["Both Sensors Offline"] = (s_off, a_off, w_off, c_off)
overview_rows.append({
    "Scenario": "Both Sensors Offline",
    "Risk Level": s_off.risk_level,
    "Score (0-100)": s_off.risk_score,
    "Confidence": s_off.confidence_level,
    "Coverage": f"{len(s_off.available_components)}/3 ({s_off.coverage_pct:.0f}%)",
    "Safety Override": s_off.safety_override_applied,
    "NO2 (µg/m³)": None,
    "P(Potable)": None,
    "Anomaly": None,
})

overview_df = pd.DataFrame(overview_rows)
display(overview_df)
"""),
        md("## 3. Visual Comparison of Community Risk Scores Across Scenarios"),
        code("""
plot_df = overview_df.copy()
plot_df["Score_Plot"] = plot_df["Score (0-100)"].fillna(0)
color_map = {"Low": "#16A34A", "Moderate": "#D97706", "High": "#EA580C", "Critical": "#DC2626", "Unknown": "#64748B"}
colors = [color_map.get(lvl, "#64748B") for lvl in plot_df["Risk Level"]]

plt.figure(figsize=(10.5, 4.2))
bars = plt.bar(plot_df["Scenario"], plot_df["Score_Plot"], color=colors)
for bar, (_, row) in zip(bars, plot_df.iterrows()):
    lbl = "N/A (Unknown)" if pd.isna(row["Score (0-100)"]) else f"{row['Score (0-100)']:.0f} ({row['Risk Level']})"
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, lbl, ha="center", fontsize=9, fontweight="bold")
plt.ylim(0, 112)
plt.ylabel("Normalized Risk Score (0–100)")
plt.title("Project Samrakshana — End-to-End Integrated Risk Evaluation")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
"""),
        md("## 4. Deep-Dive Evidence Table: Water Contamination Alert"),
        code("""
s_alert, _, _, _ = scenario_outputs["Water Contamination Alert"]
print(f"OVERALL: {s_alert.risk_level} ({s_alert.risk_score}/100)  |  Confidence: {s_alert.confidence_level}")
rules_df = pd.DataFrame(s_alert.triggered_rules)[["component", "rule_id", "severity", "points", "max_points", "observed", "evidence"]]
display(rules_df)

print("\\nRecommended Community Actions:")
for act in s_alert.recommended_actions:
    print(f"  • {act}")
"""),
        md("## 5. Graceful Degradation Evidence: Missing Sensor Data"),
        code("""
s_miss, _, _, _ = scenario_outputs["Missing Sensor Data"]
print(f"OVERALL: {s_miss.risk_level} ({s_miss.risk_score}/100)  |  Raw: {s_miss.raw_points}/{s_miss.max_available_points} pts  |  Confidence: {s_miss.confidence_level}")
print("\\nUnavailable Components:")
for u in s_miss.unavailable_components:
    print(f"  - {u['component']}: {u['reason']}")
print("\\nWarnings Emitted:")
for w in s_miss.warnings:
    print(f"  ! {w}")
"""),
        md("## 6. Counterfactual 'What-If' Intervention Demo"),
        code("""
_, a_res, w_res, c_res = scenario_outputs["Water Contamination Alert"]
base_score = evaluate_community_risk(a_res, w_res, c_res).risk_score

interventions = [
    ("Resolve Isolation Forest anomaly", a_res, dict(w_res, is_anomaly=False, mildly_unusual=False), c_res),
    ("Restore potability probability to 72%", a_res, dict(w_res, potability_prob=0.72), c_res),
    ("Lower NO₂ below 40 µg/m³", dict(a_res, predicted_no2=35.0), w_res, c_res),
    ("Shift to Low Risk cluster", a_res, w_res, dict(c_res, risk_tier="Low Risk", cluster_id=2)),
]

cf_rows = []
for label, a2, w2, c2 in interventions:
    alt = evaluate_community_risk(a2, w2, c2)
    cf_rows.append({
        "Intervention": label,
        "Score Drop": round(base_score - alt.risk_score, 1),
        "New Score": alt.risk_score,
        "New Risk Level": alt.risk_level,
    })

display(pd.DataFrame(cf_rows).sort_values("Score Drop", ascending=False).reset_index(drop=True))
"""),
        md("""
## 7. Next Step: Live Interactive Dashboards
- **Dark-Emerald Web Dashboard:** `python dashboard.py` → `http://127.0.0.1:8000`
- **Interactive Presentation Slides:** `http://127.0.0.1:8000/presentation`
- **Streamlit + Plotly Dashboard:** `streamlit run app.py`
"""),
    ])


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "Member_1_Air_Pollution_Prediction.ipynb": build_member_1(),
        "Member_2_Water_Quality_and_Anomaly_Detection.ipynb": build_member_2(),
        "Member_3_Environmental_Risk_Clustering.ipynb": build_member_3(),
        "Member_4_Integrated_Risk_Intelligence.ipynb": build_member_4(),
    }
    for fname, nb in outputs.items():
        path = NB_DIR / fname
        path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"Wrote {path} ({len(nb['cells'])} cells, {path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
