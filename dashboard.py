"""Project Samrakshana — Innovative Interactive Web Dashboard Backend.

Serves the sleek dark-emerald web dashboard (`web/index.html`) powered by live
endpoints backed by the real trained ML artifacts and transparent rule engine.

Usage:
    python dashboard.py
    # Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from src.air_pollution import load_air_artifact, predict_no2
from src.config import (
    AIR_MODEL_PATH,
    AIR_REPORT_PATH,
    CLUSTER_MODEL_PATH,
    CLUSTER_REPORT_PATH,
    MODELS_DIR,
    PRESET_SCENARIOS,
    RAW_DATA_DIR,
    WATER_ANOMALY_PATH,
    WATER_CLASSIFIER_PATH,
    WATER_REPORT_PATH,
)
from src.risk_clustering import assign_environmental_cluster, load_clustering_artifact
from src.risk_engine import evaluate_community_risk
from src.water_quality import load_water_artifacts, predict_water_quality

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

# Preload artifacts once on startup for sub-10ms live inference
AIR_ARTIFACT = load_air_artifact(AIR_MODEL_PATH)
WATER_CLF_ARTIFACT, WATER_ANOM_ARTIFACT = load_water_artifacts(
    WATER_CLASSIFIER_PATH, WATER_ANOMALY_PATH
)
CLUSTER_ARTIFACT = load_clustering_artifact(CLUSTER_MODEL_PATH)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _compute_counterfactuals(
    air_res: Optional[Dict[str, Any]],
    water_res: Optional[Dict[str, Any]],
    cluster_res: Optional[Dict[str, Any]],
    current_score: Optional[float],
) -> List[Dict[str, Any]]:
    """Estimate single-factor interventions that would reduce risk score the fastest."""
    if current_score is None or current_score <= 0:
        return []

    interventions: List[Dict[str, Any]] = []

    if air_res and air_res.get("available") and air_res.get("predicted_no2", 0) >= 40:
        target_no2 = 35.0
        sim_air = dict(air_res, predicted_no2=target_no2)
        alt = evaluate_community_risk(sim_air, water_res, cluster_res)
        if alt.risk_score is not None and alt.risk_score < current_score:
            drop = round(current_score - alt.risk_score, 1)
            interventions.append(
                {
                    "action": "Reduce NO₂ below 40 µg/m³ (baseline band)",
                    "score_drop": drop,
                    "new_score": alt.risk_score,
                    "new_level": alt.risk_level,
                    "domain": "Air",
                }
            )

    if water_res and water_res.get("available") and water_res.get("is_anomaly"):
        sim_water = dict(water_res, is_anomaly=False, mildly_unusual=False, anomaly_percentile=55.0)
        alt = evaluate_community_risk(air_res, sim_water, cluster_res)
        if alt.risk_score is not None and alt.risk_score < current_score:
            drop = round(current_score - alt.risk_score, 1)
            interventions.append(
                {
                    "action": "Resolve Isolation Forest water anomaly",
                    "score_drop": drop,
                    "new_score": alt.risk_score,
                    "new_level": alt.risk_level,
                    "domain": "Water",
                }
            )

    if water_res and water_res.get("available") and (water_res.get("potability_prob") or 1.0) < 0.65:
        sim_water = dict(water_res, potability_prob=0.72)
        alt = evaluate_community_risk(air_res, sim_water, cluster_res)
        if alt.risk_score is not None and alt.risk_score < current_score:
            drop = round(current_score - alt.risk_score, 1)
            interventions.append(
                {
                    "action": "Restore water potability confidence ≥ 65%",
                    "score_drop": drop,
                    "new_score": alt.risk_score,
                    "new_level": alt.risk_level,
                    "domain": "Water",
                }
            )

    if cluster_res and cluster_res.get("available") and "low" not in str(cluster_res.get("risk_tier", "")).lower():
        sim_cluster = dict(cluster_res, risk_tier="Low Risk", cluster_id=2)
        alt = evaluate_community_risk(air_res, water_res, sim_cluster)
        if alt.risk_score is not None and alt.risk_score < current_score:
            drop = round(current_score - alt.risk_score, 1)
            interventions.append(
                {
                    "action": "Shift combined profile to Low Risk cluster",
                    "score_drop": drop,
                    "new_score": alt.risk_score,
                    "new_level": alt.risk_level,
                    "domain": "Cluster",
                }
            )

    interventions.sort(key=lambda x: x["score_drop"], reverse=True)
    return interventions[:3]


async def index(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def presentation_page(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "presentation.html")


async def api_reports(request: Request) -> JSONResponse:
    payload = {
        "training_summary": _read_json(MODELS_DIR / "training_summary.json"),
        "air_report": _read_json(AIR_REPORT_PATH),
        "water_report": _read_json(WATER_REPORT_PATH),
        "cluster_report": _read_json(CLUSTER_REPORT_PATH),
        "presets": PRESET_SCENARIOS,
        "is_synthetic_fallback": (RAW_DATA_DIR / ".sample_data_manifest.json").exists(),
        "artifacts_loaded": {
            "air": AIR_ARTIFACT is not None,
            "water_classifier": WATER_CLF_ARTIFACT is not None,
            "water_anomaly": WATER_ANOM_ARTIFACT is not None,
            "clustering": CLUSTER_ARTIFACT is not None,
        },
    }
    return JSONResponse(payload)


async def api_evaluate(request: Request) -> JSONResponse:
    """Evaluate quick-simulator slider values using the exact Python rule engine."""
    body = await request.json()

    air_offline = bool(body.get("air_offline", False))
    water_offline = bool(body.get("water_offline", False))
    cluster_offline = bool(body.get("cluster_offline", False))

    if air_offline:
        air_res: Dict[str, Any] = {"available": False, "reason": "Air sensor station marked offline."}
    else:
        no2 = float(body.get("no2", 32.0))
        air_res = {
            "available": True,
            "predicted_no2": no2,
            "model_name": (AIR_ARTIFACT or {}).get("model_name", "XGBoost Regressor"),
            "partial_input": False,
        }

    if water_offline:
        water_res: Dict[str, Any] = {"available": False, "reason": "Water quality lab marked offline."}
    else:
        pot_prob = float(body.get("potability_prob", 0.78))
        is_anom = bool(body.get("is_anomaly", False))
        water_res = {
            "available": True,
            "potability_prob": pot_prob,
            "predicted_potable": pot_prob >= 0.5,
            "is_anomaly": is_anom,
            "mildly_unusual": False,
            "anomaly_percentile": 2.4 if is_anom else 66.0,
            "partial_input": False,
        }

    if cluster_offline:
        cluster_res: Dict[str, Any] = {"available": False, "reason": "Environmental clustering unavailable."}
    else:
        tier = str(body.get("cluster_tier", "Low Risk"))
        cid_map = {"Low Risk": 2, "Moderate Risk": 1, "Elevated Risk": 4, "High Risk": 0}
        driver_map = {
            "Low Risk": ["All air and water indicators near baseline"],
            "Moderate Risk": ["NO2(GT) (+0.98σ vs mean)", "PT08.S1(CO) (+0.96σ vs mean)"],
            "Elevated Risk": ["Organic_carbon (+3.12σ vs mean)", "Trihalomethanes (+3.06σ vs mean)"],
            "High Risk": ["Turbidity (+3.57σ vs mean)", "Solids (+2.91σ vs mean)"],
        }
        cluster_res = {
            "available": True,
            "cluster_id": cid_map.get(tier, 2),
            "risk_tier": tier,
            "top_risk_drivers": driver_map.get(tier, []),
            "partial_features_imputed": False,
        }

    summary = evaluate_community_risk(air_res, water_res, cluster_res)
    interventions = _compute_counterfactuals(air_res, water_res, cluster_res, summary.risk_score)
    return JSONResponse(
        {
            "summary": summary.to_dict(),
            "air_result": air_res,
            "water_result": water_res,
            "cluster_result": cluster_res,
            "counterfactuals": interventions,
        }
    )


async def api_predict(request: Request) -> JSONResponse:
    """Run REAL inference through all saved .joblib ML pipelines + rule engine."""
    body = await request.json()
    air_enabled = bool(body.get("air_enabled", True))
    water_enabled = bool(body.get("water_enabled", True))
    air_features = body.get("air") if air_enabled else None
    water_features = body.get("water") if water_enabled else None

    air_res = predict_no2(air_features, artifact=AIR_ARTIFACT)
    water_res = predict_water_quality(
        water_features,
        clf_artifact=WATER_CLF_ARTIFACT,
        anom_artifact=WATER_ANOM_ARTIFACT,
    )
    cluster_res = assign_environmental_cluster(
        predicted_no2=air_res.get("predicted_no2") if air_res.get("available") else None,
        air_features=air_features,
        water_features=water_features,
        artifact=CLUSTER_ARTIFACT,
    )
    summary = evaluate_community_risk(air_res, water_res, cluster_res)
    interventions = _compute_counterfactuals(air_res, water_res, cluster_res, summary.risk_score)
    return JSONResponse(
        {
            "summary": summary.to_dict(),
            "air_result": air_res,
            "water_result": water_res,
            "cluster_result": cluster_res,
            "counterfactuals": interventions,
        }
    )


app = Starlette(
    debug=False,
    routes=[
        Route("/", index),
        Route("/presentation", presentation_page),
        Route("/api/reports", api_reports),
        Route("/api/evaluate", api_evaluate, methods=["POST"]),
        Route("/api/predict", api_predict, methods=["POST"]),
    ],
)

if __name__ == "__main__":
    print("Project Samrakshana interactive dashboard running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
