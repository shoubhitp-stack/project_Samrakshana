"""Transparent, rule-based Community Risk Summary engine (Component 4).

Consolidates outputs from:
- Component 1: Air Pollution Prediction (NO2(GT) µg/m³)
- Component 2: Water Quality Classifier + Isolation Forest Anomaly Detector
- Component 3: Environmental Risk Pattern Clustering (KMeans + PCA)

Design principles:
1. Full Explainability: Every point added to the score is emitted as an explicit
   evidence rule with threshold, measured value, severity, and plain-English text.
2. Graceful Degradation: Missing inputs or missing model artifacts never crash the
   engine and never masquerade as "safe". The score is normalized over *available*
   component weights, coverage and confidence are lowered, and warnings are emitted.
3. Safety Floors: Severe air alerts or simultaneous low-potability + anomalous
   water samples prevent the overall tier from falling below High Risk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.config import NO2_THRESHOLDS

AIR_MAX_POINTS = 40.0
WATER_MAX_POINTS = 40.0
CLUSTER_MAX_POINTS = 20.0

WATER_CLASSIFIER_MAX_POINTS = 24.0
WATER_ANOMALY_MAX_POINTS = 16.0


@dataclass
class TriggeredRule:
    component: str
    rule_id: str
    severity: str  # "info" | "moderate" | "high" | "critical"
    points: float
    max_points: float
    threshold: str
    observed: str
    evidence: str


@dataclass
class RiskSummary:
    risk_level: str  # "Low" | "Moderate" | "High" | "Critical" | "Unknown"
    risk_score: Optional[float]  # Normalized 0..100 over available components
    raw_points: float
    max_available_points: float
    confidence_level: str  # "High" | "Medium" | "Low" | "Insufficient Data"
    coverage_pct: float
    available_components: List[str] = field(default_factory=list)
    unavailable_components: List[Dict[str, str]] = field(default_factory=list)
    triggered_rules: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    safety_override_applied: bool = False
    component_breakdown: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _score_to_risk_level(score: float) -> str:
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 25.0:
        return "Moderate"
    return "Low"


def _bump_at_least(current: str, minimum: str) -> tuple[str, bool]:
    order = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}
    if order.get(current, -1) < order[minimum]:
        return minimum, True
    return current, False


def evaluate_community_risk(
    air_result: Optional[Dict[str, Any]] = None,
    water_result: Optional[Dict[str, Any]] = None,
    cluster_result: Optional[Dict[str, Any]] = None,
) -> RiskSummary:
    """Compute an explainable, fault-tolerant Community Risk Summary."""
    raw_points = 0.0
    max_available_points = 0.0
    available: List[str] = []
    unavailable: List[Dict[str, str]] = []
    rules: List[TriggeredRule] = []
    warnings: List[str] = []
    actions: List[str] = []
    breakdown: Dict[str, Any] = {}

    partial_penalty = False
    severe_air_flag = False
    severe_water_combo_flag = False

    # ------------------------------------------------------------------
    # Component 1: Air Pollution Prediction (max 40 pts)
    # ------------------------------------------------------------------
    if air_result and air_result.get("available") and air_result.get("predicted_no2") is not None:
        no2 = float(air_result["predicted_no2"])
        available.append("Air Pollution Prediction")
        max_available_points += AIR_MAX_POINTS

        if no2 >= NO2_THRESHOLDS["severe"]:
            pts, sev = 40.0, "critical"
            evidence = (
                f"Predicted NO₂ ({no2:.1f} µg/m³) reached or exceeded the severe "
                f"WHO 1-hour guideline threshold ({NO2_THRESHOLDS['severe']:.0f} µg/m³)."
            )
            threshold_str = f"≥ {NO2_THRESHOLDS['severe']:.0f} µg/m³"
            severe_air_flag = True
            actions.append("Issue short-term air-quality advisory; advise sensitive groups to limit outdoor exertion.")
        elif no2 >= NO2_THRESHOLDS["high"]:
            pts, sev = 26.0, "high"
            evidence = (
                f"Predicted NO₂ ({no2:.1f} µg/m³) exceeded the high screening "
                f"threshold ({NO2_THRESHOLDS['high']:.0f} µg/m³)."
            )
            threshold_str = f"{NO2_THRESHOLDS['high']:.0f}–{NO2_THRESHOLDS['severe'] - 0.1:.1f} µg/m³"
            actions.append("Increase air-station monitoring frequency and inspect nearby traffic/industrial sources.")
        elif no2 >= NO2_THRESHOLDS["moderate"]:
            pts, sev = 12.0, "moderate"
            evidence = (
                f"Predicted NO₂ ({no2:.1f} µg/m³) is in the moderate band "
                f"({NO2_THRESHOLDS['moderate']:.0f}–{NO2_THRESHOLDS['high'] - 0.1:.1f} µg/m³)."
            )
            threshold_str = f"{NO2_THRESHOLDS['moderate']:.0f}–{NO2_THRESHOLDS['high'] - 0.1:.1f} µg/m³"
        else:
            pts, sev = 0.0, "info"
            evidence = (
                f"Predicted NO₂ ({no2:.1f} µg/m³) is below the moderate screening "
                f"threshold ({NO2_THRESHOLDS['moderate']:.0f} µg/m³)."
            )
            threshold_str = f"< {NO2_THRESHOLDS['moderate']:.0f} µg/m³"

        raw_points += pts
        rules.append(
            TriggeredRule(
                component="Air Pollution",
                rule_id=f"AIR_NO2_{sev.upper()}",
                severity=sev,
                points=pts,
                max_points=AIR_MAX_POINTS,
                threshold=threshold_str,
                observed=f"{no2:.1f} µg/m³",
                evidence=evidence,
            )
        )

        if air_result.get("partial_input"):
            imputed = air_result.get("imputed_features", [])
            partial_penalty = True
            warnings.append(
                f"Air Pollution used median imputation for {len(imputed)} missing input(s): {', '.join(imputed)}."
            )

        breakdown["air"] = {
            "status": "Available",
            "points": pts,
            "max_points": AIR_MAX_POINTS,
            "predicted_no2": no2,
            "model_name": air_result.get("model_name"),
            "partial_input": bool(air_result.get("partial_input", False)),
        }
    else:
        reason = (air_result or {}).get("reason", "Air pollution component unavailable.")
        unavailable.append({"component": "Air Pollution Prediction", "reason": reason})
        warnings.append(f"Air Pollution unavailable: {reason}")
        breakdown["air"] = {"status": "Unavailable", "reason": reason, "points": None, "max_points": AIR_MAX_POINTS}

    # ------------------------------------------------------------------
    # Component 2: Water Quality Classification & Anomaly Detection (max 40 pts)
    # ------------------------------------------------------------------
    if water_result and water_result.get("available"):
        water_pts = 0.0
        water_max = 0.0
        prob = water_result.get("potability_prob")
        is_anom = water_result.get("is_anomaly")
        mildly_unusual = bool(water_result.get("mildly_unusual", False))

        if prob is not None:
            p = float(prob)
            water_max += WATER_CLASSIFIER_MAX_POINTS
            if p < 0.30:
                pts, sev = 24.0, "critical"
                evidence = (
                    f"Water potability probability ({p * 100:.1f}%) is very low "
                    "(below 30% screening threshold)."
                )
                threshold_str = "< 30% P(Potable)"
                actions.append("Prioritize immediate certified laboratory water testing before consumption.")
            elif p < 0.45:
                pts, sev = 18.0, "high"
                evidence = (
                    f"Water potability probability ({p * 100:.1f}%) fell below "
                    "the 45% potability caution threshold."
                )
                threshold_str = "30%–44.9% P(Potable)"
                actions.append("Schedule confirmatory physicochemical and microbial water sampling.")
            elif p < 0.65:
                pts, sev = 10.0, "moderate"
                evidence = (
                    f"Water potability probability ({p * 100:.1f}%) is borderline "
                    "(45%–64.9%); classifier confidence is limited due to known label noise."
                )
                threshold_str = "45%–64.9% P(Potable)"
            else:
                pts, sev = 0.0, "info"
                evidence = (
                    f"Water potability probability ({p * 100:.1f}%) is at or above "
                    "the 65% screening band (still not a substitute for lab microbial testing)."
                )
                threshold_str = "≥ 65% P(Potable)"

            water_pts += pts
            rules.append(
                TriggeredRule(
                    component="Water Quality (Classifier)",
                    rule_id=f"WATER_POTABILITY_{sev.upper()}",
                    severity=sev,
                    points=pts,
                    max_points=WATER_CLASSIFIER_MAX_POINTS,
                    threshold=threshold_str,
                    observed=f"{p * 100:.1f}%",
                    evidence=evidence,
                )
            )
        else:
            warnings.append("Water potability classifier output was unavailable; scoring relies on anomaly detection only.")

        if is_anom is not None:
            water_max += WATER_ANOMALY_MAX_POINTS
            pct = water_result.get("anomaly_percentile")
            pct_str = f" ({pct:.1f}th normality percentile)" if pct is not None else ""
            if is_anom:
                pts, sev = 16.0, "critical"
                evidence = (
                    f"Water sample flagged as anomalous by Isolation Forest{pct_str}, "
                    "indicating unusual chemical values independent of supervised labels."
                )
                threshold_str = "Isolation Forest flag = Anomaly"
                actions.append("Quarantine/inspect water source and check sensors for faults or contamination spikes.")
            elif mildly_unusual:
                pts, sev = 6.0, "moderate"
                evidence = (
                    f"Water sample is mildly unusual{pct_str} (bottom 15% of training normality scores), "
                    "though not flagged as a strict anomaly."
                )
                threshold_str = "Bottom 15% normality score"
            else:
                pts, sev = 0.0, "info"
                evidence = (
                    f"Water sample falls within the normal training distribution{pct_str} "
                    "according to Isolation Forest."
                )
                threshold_str = "Normal inlier"

            water_pts += pts
            rules.append(
                TriggeredRule(
                    component="Water Quality (Anomaly)",
                    rule_id=f"WATER_ANOMALY_{sev.upper()}",
                    severity=sev,
                    points=pts,
                    max_points=WATER_ANOMALY_MAX_POINTS,
                    threshold=threshold_str,
                    observed="Anomaly" if is_anom else ("Unusual" if mildly_unusual else "Normal"),
                    evidence=evidence,
                )
            )
        else:
            warnings.append("Water anomaly detector output was unavailable; scoring relies on classifier only.")

        if prob is not None and is_anom is True and float(prob) < 0.35:
            severe_water_combo_flag = True

        if water_max > 0:
            available.append("Water Quality & Anomaly Screening")
            raw_points += min(water_pts, water_max)
            max_available_points += water_max
            if water_result.get("partial_input"):
                imputed = water_result.get("imputed_features", [])
                partial_penalty = True
                warnings.append(
                    f"Water Quality used median imputation for {len(imputed)} missing parameter(s): {', '.join(imputed)}."
                )
            breakdown["water"] = {
                "status": "Available",
                "points": round(min(water_pts, water_max), 1),
                "max_points": water_max,
                "potability_prob": prob,
                "is_anomaly": is_anom,
                "anomaly_percentile": water_result.get("anomaly_percentile"),
                "partial_input": bool(water_result.get("partial_input", False)),
            }
        else:
            reason = "Neither water classifier nor anomaly detector returned an output."
            unavailable.append({"component": "Water Quality & Anomaly Screening", "reason": reason})
            warnings.append(f"Water Quality unavailable: {reason}")
            breakdown["water"] = {"status": "Unavailable", "reason": reason, "points": None, "max_points": WATER_MAX_POINTS}
    else:
        reason = (water_result or {}).get("reason", "Water quality component unavailable.")
        unavailable.append({"component": "Water Quality & Anomaly Screening", "reason": reason})
        warnings.append(f"Water Quality unavailable: {reason}")
        breakdown["water"] = {"status": "Unavailable", "reason": reason, "points": None, "max_points": WATER_MAX_POINTS}

    # ------------------------------------------------------------------
    # Component 3: Environmental Risk Pattern Clustering (max 20 pts)
    # ------------------------------------------------------------------
    if cluster_result and cluster_result.get("available") and cluster_result.get("risk_tier"):
        tier = str(cluster_result["risk_tier"])
        cid = cluster_result.get("cluster_id")
        available.append("Environmental Risk Pattern Clustering")
        max_available_points += CLUSTER_MAX_POINTS

        tier_lower = tier.lower()
        if "high" in tier_lower:
            pts, sev = 20.0, "high"
            actions.append("Review multi-indicator cluster drivers and prioritize joint air/water field investigation.")
        elif "elevated" in tier_lower:
            pts, sev = 15.0, "high"
        elif "moderate" in tier_lower:
            pts, sev = 10.0, "moderate"
        else:
            pts, sev = 0.0, "info"

        drivers = cluster_result.get("top_risk_drivers") or []
        driver_note = f" Key drivers: {', '.join(drivers[:2])}." if drivers else ""
        evidence = f"Observation mapped to Cluster {cid} ({tier}).{driver_note}"

        raw_points += pts
        rules.append(
            TriggeredRule(
                component="Environmental Clustering",
                rule_id=f"CLUSTER_{sev.upper()}",
                severity=sev,
                points=pts,
                max_points=CLUSTER_MAX_POINTS,
                threshold="Relative cluster severity tier",
                observed=f"Cluster {cid} ({tier})",
                evidence=evidence,
            )
        )

        if cluster_result.get("partial_features_imputed"):
            imputed = cluster_result.get("imputed_features", [])
            partial_penalty = True
            warnings.append(
                f"Risk Clustering imputed {len(imputed)} missing air/water feature(s) using dataset medians: {', '.join(imputed)}."
            )

        breakdown["clustering"] = {
            "status": "Available",
            "points": pts,
            "max_points": CLUSTER_MAX_POINTS,
            "cluster_id": cid,
            "risk_tier": tier,
            "partial_features_imputed": bool(cluster_result.get("partial_features_imputed", False)),
        }
    else:
        reason = (cluster_result or {}).get("reason", "Environmental clustering component unavailable.")
        unavailable.append({"component": "Environmental Risk Pattern Clustering", "reason": reason})
        warnings.append(f"Risk Clustering unavailable: {reason}")
        breakdown["clustering"] = {"status": "Unavailable", "reason": reason, "points": None, "max_points": CLUSTER_MAX_POINTS}

    # ------------------------------------------------------------------
    # Aggregation, Graceful Degradation & Safety Override
    # ------------------------------------------------------------------
    n_avail = len(available)
    coverage_pct = round(n_avail / 3.0 * 100.0, 1)

    if n_avail == 0 or max_available_points <= 0:
        return RiskSummary(
            risk_level="Unknown",
            risk_score=None,
            raw_points=0.0,
            max_available_points=0.0,
            confidence_level="Insufficient Data",
            coverage_pct=0.0,
            available_components=available,
            unavailable_components=unavailable,
            triggered_rules=[asdict(r) for r in rules],
            warnings=warnings + ["Cannot calculate a community risk score because all three ML components are unavailable."],
            recommended_actions=["Restore sensor feeds or run `python train_all.py` to regenerate missing model artifacts."],
            safety_override_applied=False,
            component_breakdown=breakdown,
        )

    normalized_score = round(min(100.0, (raw_points / max_available_points) * 100.0), 1)
    risk_level = _score_to_risk_level(normalized_score)
    override_applied = False

    if severe_air_flag:
        risk_level, applied = _bump_at_least(risk_level, "High")
        if applied:
            override_applied = True
            warnings.append("Safety override applied: Severe predicted NO₂ (≥ 200 µg/m³) raises minimum overall level to High.")

    if severe_water_combo_flag:
        risk_level, applied = _bump_at_least(risk_level, "High")
        if applied:
            override_applied = True
            warnings.append(
                "Safety override applied: Simultaneous low potability (< 35%) and Isolation Forest anomaly raises minimum overall level to High."
            )

    if n_avail == 3 and not partial_penalty:
        confidence = "High"
    elif n_avail >= 2:
        confidence = "Medium"
    else:
        confidence = "Low"
        warnings.append("Only 1 of 3 components is available; treat this partial risk summary as preliminary.")

    if not actions:
        if risk_level == "Low":
            actions.append("Continue routine environmental monitoring; no immediate community intervention triggered.")
        else:
            actions.append("Continue monitoring flagged indicators and verify against local regulatory station readings.")

    # Deduplicate actions while preserving order
    dedup_actions = list(dict.fromkeys(actions))

    return RiskSummary(
        risk_level=risk_level,
        risk_score=normalized_score,
        raw_points=round(raw_points, 1),
        max_available_points=round(max_available_points, 1),
        confidence_level=confidence,
        coverage_pct=coverage_pct,
        available_components=available,
        unavailable_components=unavailable,
        triggered_rules=[asdict(r) for r in rules],
        warnings=warnings,
        recommended_actions=dedup_actions,
        safety_override_applied=override_applied,
        component_breakdown=breakdown,
    )
