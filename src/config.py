"""Shared configuration, schemas, thresholds, and scenario presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

AIR_RAW_PATH = RAW_DATA_DIR / "AirQualityUCI.csv"
WATER_RAW_PATH = RAW_DATA_DIR / "water_potability.csv"
COMBINED_DATA_PATH = PROCESSED_DATA_DIR / "combined_environmental_metrics.csv"

AIR_MODEL_PATH = MODELS_DIR / "air_pollution_model.joblib"
AIR_REPORT_PATH = MODELS_DIR / "air_pollution_report.json"

WATER_CLASSIFIER_PATH = MODELS_DIR / "water_potability_classifier.joblib"
WATER_ANOMALY_PATH = MODELS_DIR / "water_anomaly_detector.joblib"
WATER_REPORT_PATH = MODELS_DIR / "water_quality_report.json"

CLUSTER_MODEL_PATH = MODELS_DIR / "risk_clustering_model.joblib"
CLUSTER_REPORT_PATH = MODELS_DIR / "risk_clustering_report.json"

# ---------------------------------------------------------------------------
# Component 1: UCI Air Quality Schema & Config
# ---------------------------------------------------------------------------
AIR_TARGET_COL = "NO2(GT)"

# Low-cost metal-oxide sensor readings + meteorology + calendar features.
# Reference gas analyzers (CO(GT), NMHC(GT), C6H6(GT), NOx(GT)) are intentionally
# excluded to prevent target/collinear reference-instrument leakage.
AIR_SENSOR_FEATURES: List[str] = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]
AIR_TIME_FEATURES: List[str] = ["hour", "day_of_week", "month"]
AIR_FEATURE_COLS: List[str] = AIR_SENSOR_FEATURES + AIR_TIME_FEATURES

AIR_FEATURE_LABELS: Dict[str, str] = {
    "PT08.S1(CO)": "CO Sensor (PT08.S1)",
    "PT08.S2(NMHC)": "NMHC Sensor (PT08.S2)",
    "PT08.S3(NOx)": "NOx Sensor (PT08.S3)",
    "PT08.S4(NO2)": "NO2 Sensor (PT08.S4)",
    "PT08.S5(O3)": "O3 Sensor (PT08.S5)",
    "T": "Temperature (°C)",
    "RH": "Relative Humidity (%)",
    "AH": "Absolute Humidity",
    "hour": "Hour of Day (0-23)",
    "day_of_week": "Day of Week (0=Mon)",
    "month": "Month (1-12)",
}

# Community screening thresholds for NO2 (µg/m³), informed by WHO 2021 1-hr
# guideline (200 µg/m³) and urban short-term caution bands.
NO2_THRESHOLDS = {
    "moderate": 40.0,
    "high": 100.0,
    "severe": 200.0,
}

# ---------------------------------------------------------------------------
# Component 2: Kaggle Water Potability Schema & Config
# ---------------------------------------------------------------------------
WATER_TARGET_COL = "Potability"
WATER_FEATURE_COLS: List[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

WATER_FEATURE_LABELS: Dict[str, str] = {
    "ph": "pH Level",
    "Hardness": "Hardness (mg/L)",
    "Solids": "Total Dissolved Solids (ppm)",
    "Chloramines": "Chloramines (ppm)",
    "Sulfate": "Sulfate (mg/L)",
    "Conductivity": "Conductivity (µS/cm)",
    "Organic_carbon": "Organic Carbon (ppm)",
    "Trihalomethanes": "Trihalomethanes (µg/L)",
    "Turbidity": "Turbidity (NTU)",
}

# ---------------------------------------------------------------------------
# Component 3: Combined Environmental Risk Pattern Clustering Config
# ---------------------------------------------------------------------------
CLUSTER_BASE_AIR_COLS: List[str] = [
    "NO2(GT)",
    "PT08.S1(CO)",
    "T",
    "RH",
]
CLUSTER_BASE_WATER_COLS: List[str] = [
    "ph_deviation",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
CLUSTER_FEATURE_COLS: List[str] = CLUSTER_BASE_AIR_COLS + CLUSTER_BASE_WATER_COLS

# Direction of risk for each clustering feature (+1 means higher value = higher risk,
# -1 means lower value = higher risk). Used transparently when ranking clusters.
CLUSTER_RISK_DIRECTION: Dict[str, float] = {
    "NO2(GT)": 1.5,
    "PT08.S1(CO)": 1.1,
    "T": 0.25,
    "RH": 0.15,
    "ph_deviation": 1.4,
    "Solids": 0.9,
    "Chloramines": 0.85,
    "Sulfate": 0.85,
    "Organic_carbon": 0.75,
    "Trihalomethanes": 0.95,
    "Turbidity": 1.15,
}

# ---------------------------------------------------------------------------
# Risk Level Palette & Scenario Presets for Dashboard
# ---------------------------------------------------------------------------
RISK_COLORS: Dict[str, str] = {
    "Low": "#15803D",
    "Moderate": "#B45309",
    "High": "#C2410C",
    "Critical": "#B91C1C",
    "Unknown": "#475569",
}

RISK_BG_COLORS: Dict[str, str] = {
    "Low": "#DCFCE7",
    "Moderate": "#FEF3C7",
    "High": "#FFEDD5",
    "Critical": "#FEE2E2",
    "Unknown": "#E2E8F0",
}

PRESET_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Normal Day": {
        "description": "Balanced urban air quality and nominal drinking-water chemistry.",
        "air_enabled": True,
        "water_enabled": True,
        "air": {
            "PT08.S1(CO)": 920.0,
            "PT08.S2(NMHC)": 740.0,
            "PT08.S3(NOx)": 1060.0,
            "PT08.S4(NO2)": 1180.0,
            "PT08.S5(O3)": 760.0,
            "T": 21.5,
            "RH": 48.0,
            "AH": 0.95,
            "hour": 11,
            "day_of_week": 2,
            "month": 4,
        },
        "water": {
            "ph": 7.1,
            "Hardness": 185.0,
            "Solids": 16500.0,
            "Chloramines": 6.4,
            "Sulfate": 305.0,
            "Conductivity": 395.0,
            "Organic_carbon": 11.8,
            "Trihalomethanes": 58.0,
            "Turbidity": 3.1,
        },
    },
    "High Smog Event": {
        "description": "Evening traffic inversion with sharply elevated NO₂/CO sensor responses; water remains nominal.",
        "air_enabled": True,
        "water_enabled": True,
        "air": {
            "PT08.S1(CO)": 1880.0,
            "PT08.S2(NMHC)": 1820.0,
            "PT08.S3(NOx)": 360.0,
            "PT08.S4(NO2)": 2450.0,
            "PT08.S5(O3)": 2150.0,
            "T": 31.0,
            "RH": 68.0,
            "AH": 1.82,
            "hour": 19,
            "day_of_week": 4,
            "month": 11,
        },
        "water": {
            "ph": 7.0,
            "Hardness": 192.0,
            "Solids": 18200.0,
            "Chloramines": 6.8,
            "Sulfate": 318.0,
            "Conductivity": 410.0,
            "Organic_carbon": 12.6,
            "Trihalomethanes": 62.0,
            "Turbidity": 3.4,
        },
    },
    "Water Contamination Alert": {
        "description": "Mild air conditions paired with extreme pH drop, high turbidity, dissolved solids, and sulfate spikes.",
        "air_enabled": True,
        "water_enabled": True,
        "air": {
            "PT08.S1(CO)": 980.0,
            "PT08.S2(NMHC)": 810.0,
            "PT08.S3(NOx)": 940.0,
            "PT08.S4(NO2)": 1280.0,
            "PT08.S5(O3)": 840.0,
            "T": 23.0,
            "RH": 54.0,
            "AH": 1.12,
            "hour": 14,
            "day_of_week": 1,
            "month": 7,
        },
        "water": {
            "ph": 3.2,
            "Hardness": 315.0,
            "Solids": 49500.0,
            "Chloramines": 12.4,
            "Sulfate": 495.0,
            "Conductivity": 690.0,
            "Organic_carbon": 26.5,
            "Trihalomethanes": 118.0,
            "Turbidity": 7.8,
        },
    },
    "Missing Sensor Data": {
        "description": "Demonstrates graceful degradation: water lab station is offline while air sensors report elevated NO₂.",
        "air_enabled": True,
        "water_enabled": False,
        "air": {
            "PT08.S1(CO)": 1390.0,
            "PT08.S2(NMHC)": 1240.0,
            "PT08.S3(NOx)": 640.0,
            "PT08.S4(NO2)": 1790.0,
            "PT08.S5(O3)": 1310.0,
            "T": 27.5,
            "RH": 61.0,
            "AH": 1.48,
            "hour": 18,
            "day_of_week": 3,
            "month": 10,
        },
        "water": {
            "ph": None,
            "Hardness": None,
            "Solids": None,
            "Chloramines": None,
            "Sulfate": None,
            "Conductivity": None,
            "Organic_carbon": None,
            "Trihalomethanes": None,
            "Turbidity": None,
        },
    },
}


def ensure_directories() -> None:
    """Create project data and model directories if they do not exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
