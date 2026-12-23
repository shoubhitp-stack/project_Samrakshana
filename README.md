# Project Samrakshana: Integrated Community Environmental Risk Intelligence

**Social Cause:** Environmental protection and community well-being.

Project Samrakshana is an end-to-end Machine Learning and interactive Streamlit dashboard that consolidates independent environmental models—air pollution regression, water potability classification, unsupervised anomaly detection, and multi-domain risk clustering—into a transparent, explainable community risk summary with graceful degradation for missing sensors or artifacts.

---

## Architecture Overview

```text
project-samrakshana/
├── .streamlit/config.toml           # Clean light environmental-intelligence theme
├── data/
│   ├── raw/
│   │   ├── AirQualityUCI.csv        # Fallback matching exact UCI semicolon/comma-decimal schema
│   │   └── water_potability.csv     # Fallback matching exact Kaggle schema with realistic NaNs
│   └── processed/
│       └── combined_environmental_metrics.csv
├── models/                          # Saved .joblib artifacts & evaluation JSON reports
├── scripts/
│   └── generate_sample_data.py      # Generates realistic fallback CSVs
├── src/
│   ├── config.py                    # Shared paths, schemas, thresholds & preset scenarios
│   ├── air_pollution.py             # Component 1: Regression (Linear, RF, XGBoost)
│   ├── water_quality.py             # Component 2: Classification + Isolation Forest Anomaly Detection
│   ├── risk_clustering.py           # Component 3: KMeans (silhouette-optimized) + 2D PCA
│   └── risk_engine.py               # Transparent rule-based Community Risk Summary engine
├── tests/
│   └── test_risk_engine.py          # Unit tests for normal, override, and missing-component cases
├── train_all.py                     # Master training & evaluation orchestrator
├── app.py                           # Component 4: 5-Tab Streamlit + Plotly Dashboard
├── requirements.txt
└── README.md
```

---

## Quick Start

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate fallback datasets** (matching exact UCI & Kaggle schemas):
   ```bash
   python scripts/generate_sample_data.py
   ```

3. **Train, evaluate, and save all three ML components**:
   ```bash
   python train_all.py
   ```

4. **Run unit tests**:
   ```bash
   pytest -v
   ```

5. **Launch the interactive dark-emerald web dashboard (recommended showcase UI)**:
   ```bash
   python dashboard.py
   # Open http://127.0.0.1:8000
   ```

6. **Or launch the multi-tab Streamlit + Plotly dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## Switching to Real Open-Source Datasets

The pipeline automatically detects standard UCI (`;` delimiter, `,` decimal, `-200` sentinel) and Kaggle (`,`, `.`, `NaN`) formats:

1. **UCI Air Quality:** Download `AirQualityUCI.csv` from https://archive.ics.uci.edu/dataset/360/air+quality and place it at `data/raw/AirQualityUCI.csv`.
2. **Kaggle Water Potability:** Download `water_potability.csv` from https://www.kaggle.com/datasets/adityakadiwal/water-potability and place it at `data/raw/water_potability.csv`.
3. Delete `data/raw/.sample_data_manifest.json` so the dashboard reports real datasets.
4. Re-run `python train_all.py`.

---

## Model Evaluation Summary (Fallback Dataset Run)

### Component 1 — Air Pollution Prediction (`NO2(GT)`, µg/m³)
- **Split strategy:** Chronological 80/20 split (1,746 train / 437 test rows)
- **Leakage prevention:** Reference gas analyzers (`CO(GT)`, `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`) are excluded; only low-cost metal-oxide sensors (`PT08.S1`–`S5`), weather (`T`, `RH`, `AH`), and calendar features are used.

| Model | RMSE (µg/m³) | MAE (µg/m³) | R² |
| --- | ---: | ---: | ---: |
| **XGBoost Regressor (Selected)** | **7.995** | **6.064** | **0.9575** |
| Random Forest Regressor | 8.377 | 6.244 | 0.9533 |
| Linear Regression | 9.042 | 6.580 | 0.9456 |

### Component 2 — Water Quality Classification & Anomaly Detection
- **Split strategy:** Stratified 80/20 split (2,620 train / 656 test rows)
- **Missing value handling:** Median imputation bundled inside scikit-learn pipelines.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost Classifier (Selected)** | **0.6402** | **0.5180** | **0.6397** | **0.5725** | **0.7158** |
| Gradient Boosting Classifier | 0.6662 | 0.5737 | 0.4413 | 0.4989 | 0.7033 |
| Random Forest Classifier | 0.6509 | 0.5290 | 0.6640 | 0.5889 | 0.6913 |
| Logistic Regression | 0.5808 | 0.4573 | 0.6073 | 0.5217 | 0.6331 |

- **Unsupervised Anomaly Detection (`IsolationForest`):** Trained completely **without labels** (`contamination=0.06`), flagging **35 anomalies (5.34%)** on the holdout set to catch unusual chemical spikes independently of noisy potability labels.

### Component 3 — Environmental Risk Pattern Clustering (`KMeans + PCA`)
- **Features:** 11 standardized air & water indicators (`NO2(GT)`, `PT08.S1(CO)`, `T`, `RH`, `ph_deviation`, `Solids`, `Chloramines`, `Sulfate`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`).
- **Optimization:** Optimal `k=5` selected by highest Silhouette Score among `k ≥ 3` (`Silhouette=0.1732`, `Davies-Bouldin=1.4274`).
- **Transparent Tier Criteria:** Weighted mean of standardized cluster-center z-scores ranks clusters from lowest to highest risk:
  - **Cluster 2 — Low Risk:** n=309 (25.8%), severity `-0.3382`
  - **Cluster 3 — Moderate Risk:** n=406 (33.8%), severity `-0.2984`
  - **Cluster 1 — Moderate Risk:** n=422 (35.2%), severity `+0.3318` (elevated NO₂/CO air regime)
  - **Cluster 4 — Elevated Risk:** n=33 (2.8%), severity `+1.0313` (alkaline/DBP water regime)
  - **Cluster 0 — High Risk:** n=30 (2.5%), severity `+1.7198` (acidic/turbid/high-solids water regime)

---

## Explainable Risk Engine (`src/risk_engine.py`)

- **Air Pollution (max 40 pts):** Threshold bands aligned with short-term urban screening & WHO 1-hour NO₂ guideline (`≥ 200 µg/m³`).
- **Water Quality (max 40 pts):** Potability probability bands (max 24 pts) + Isolation Forest anomaly score/flag (max 16 pts).
- **Risk Pattern Cluster (max 20 pts):** Relative cluster tier (`Low=0`, `Moderate=10`, `Elevated=15`, `High=20`).
- **Graceful Degradation:** Missing inputs or missing `.joblib` files never silently count as zero risk. Scores are normalized over *available* component weights, coverage and confidence drop accordingly, and explicit warnings are shown.
- **Safety Overrides:** Severe NO₂ (`≥ 200 µg/m³`) or simultaneous low potability (`< 35%`) + anomaly status prevents the overall level from falling below **High**.

---

## Limitations & Ethical Disclaimer

1. **Synthetic Fallback Data:** Initial saved metrics reflect realistic fallback CSVs; replace with official UCI and Kaggle CSVs and retrain for real-world benchmarking.
2. **Water Label Noise & Missing Hazards:** The Kaggle Water Potability dataset contains noisy labels, class imbalance (~61/39), significant missingness (`ph`, `Sulfate`), and lacks microbial (E. coli), heavy metal, and pesticide measurements. A high potability score **never guarantees safe drinking water**.
3. **Cross-Dataset Fusion Caveat:** UCI Air Quality and Kaggle Water Potability do not share timestamps or site IDs. Combined clustering reveals exploratory multi-domain patterns, not causal air-to-water relationships.
4. **Screening Only:** All outputs are decision-support aids to prioritize field investigation and certified laboratory testing—never a replacement for regulatory monitoring.
