"""Unit tests for Project Samrakshana's explainable risk engine & graceful degradation."""

from __future__ import annotations

import pytest

from src.risk_engine import evaluate_community_risk


def test_normal_low_risk_all_components_available():
    air = {"available": True, "predicted_no2": 28.5, "model_name": "XGBoost Regressor", "partial_input": False}
    water = {
        "available": True,
        "potability_prob": 0.78,
        "is_anomaly": False,
        "mildly_unusual": False,
        "anomaly_percentile": 68.0,
        "partial_input": False,
    }
    cluster = {
        "available": True,
        "cluster_id": 0,
        "risk_tier": "Low Risk",
        "top_risk_drivers": ["All indicators near baseline"],
        "partial_features_imputed": False,
    }

    summary = evaluate_community_risk(air, water, cluster)
    assert summary.risk_level == "Low"
    assert summary.risk_score == 0.0
    assert summary.confidence_level == "High"
    assert summary.coverage_pct == 100.0
    assert len(summary.unavailable_components) == 0
    assert summary.safety_override_applied is False
    assert len(summary.triggered_rules) == 4  # air + water clf + water anomaly + cluster


def test_critical_risk_multiple_hazards():
    air = {"available": True, "predicted_no2": 235.0, "partial_input": False}
    water = {
        "available": True,
        "potability_prob": 0.18,
        "is_anomaly": True,
        "anomaly_percentile": 1.2,
        "partial_input": False,
    }
    cluster = {
        "available": True,
        "cluster_id": 3,
        "risk_tier": "High Risk",
        "top_risk_drivers": ["NO2(GT) (+2.10σ vs mean)", "Turbidity (+1.85σ vs mean)"],
        "partial_features_imputed": False,
    }

    summary = evaluate_community_risk(air, water, cluster)
    assert summary.risk_level == "Critical"
    assert summary.risk_score == 100.0
    assert summary.confidence_level == "High"
    rule_ids = {r["rule_id"] for r in summary.triggered_rules}
    assert "AIR_NO2_CRITICAL" in rule_ids
    assert "WATER_POTABILITY_CRITICAL" in rule_ids
    assert "WATER_ANOMALY_CRITICAL" in rule_ids
    assert "CLUSTER_HIGH" in rule_ids


def test_missing_water_component_normalizes_score_and_warns():
    air = {"available": True, "predicted_no2": 145.0, "partial_input": False}
    water = {"available": False, "reason": "Water lab sensor offline."}
    cluster = {
        "available": True,
        "cluster_id": 1,
        "risk_tier": "Moderate Risk",
        "top_risk_drivers": ["NO2(GT) (+1.10σ vs mean)"],
        "partial_features_imputed": True,
        "imputed_features": ["ph_deviation", "Turbidity"],
    }

    summary = evaluate_community_risk(air, water, cluster)
    # 26 (air) + 10 (cluster) = 36 / 60 available = 60.0 -> High Risk!
    assert summary.max_available_points == 60.0
    assert summary.raw_points == 36.0
    assert summary.risk_score == pytest.approx(60.0, abs=0.1)
    assert summary.risk_level == "High"
    assert summary.confidence_level == "Medium"
    assert summary.coverage_pct == pytest.approx(66.7, abs=0.1)
    assert len(summary.unavailable_components) == 1
    assert "Water Quality" in summary.unavailable_components[0]["component"]
    assert any("imputed" in w.lower() for w in summary.warnings)


def test_safety_override_severe_air_with_safe_water():
    air = {"available": True, "predicted_no2": 225.0, "partial_input": False}
    water = {"available": True, "potability_prob": 0.85, "is_anomaly": False, "partial_input": False}
    cluster = {"available": True, "cluster_id": 0, "risk_tier": "Low Risk", "partial_features_imputed": False}

    # Raw score = 40 / 100 = 40.0 (Moderate), but severe NO2 >= 200 triggers safety override -> High
    summary = evaluate_community_risk(air, water, cluster)
    assert summary.risk_score == 40.0
    assert summary.risk_level == "High"
    assert summary.safety_override_applied is True
    assert any("override" in w.lower() for w in summary.warnings)


def test_safety_override_water_combo():
    air = {"available": True, "predicted_no2": 18.0, "partial_input": False}
    water = {"available": True, "potability_prob": 0.25, "is_anomaly": True, "anomaly_percentile": 0.8, "partial_input": False}
    cluster = {"available": True, "cluster_id": 0, "risk_tier": "Low Risk", "partial_features_imputed": False}

    # Raw score = 24 + 16 = 40 / 100 (Moderate), safety override bumps to High
    summary = evaluate_community_risk(air, water, cluster)
    assert summary.risk_score == 40.0
    assert summary.risk_level == "High"
    assert summary.safety_override_applied is True


def test_single_component_only_gives_low_confidence():
    water = {"available": True, "potability_prob": 0.42, "is_anomaly": False, "partial_input": False}
    summary = evaluate_community_risk(air_result=None, water_result=water, cluster_result=None)

    assert summary.confidence_level == "Low"
    assert summary.max_available_points == 40.0
    assert summary.risk_score == pytest.approx(45.0, abs=0.1)  # 18 / 40
    assert summary.risk_level == "Moderate"
    assert len(summary.unavailable_components) == 2


def test_all_components_missing_returns_unknown():
    summary = evaluate_community_risk(None, None, None)
    assert summary.risk_level == "Unknown"
    assert summary.risk_score is None
    assert summary.confidence_level == "Insufficient Data"
    assert summary.coverage_pct == 0.0
    assert len(summary.unavailable_components) == 3
    assert any("unavailable" in w.lower() for w in summary.warnings)


def test_water_only_anomaly_detector_available():
    water = {
        "available": True,
        "potability_prob": None,
        "is_anomaly": True,
        "anomaly_percentile": 2.0,
        "partial_input": False,
    }
    summary = evaluate_community_risk(None, water, None)
    assert summary.max_available_points == 16.0
    assert summary.raw_points == 16.0
    assert summary.risk_score == 100.0
    assert summary.risk_level == "Critical"
    assert any("classifier output was unavailable" in w.lower() for w in summary.warnings)
