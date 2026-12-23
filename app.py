"""Project Samrakshana — Simple, high-impact environmental risk dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.air_pollution import load_air_artifact, predict_no2
from src.config import (
    AIR_FEATURE_COLS,
    AIR_FEATURE_LABELS,
    AIR_MODEL_PATH,
    AIR_REPORT_PATH,
    CLUSTER_FEATURE_COLS,
    CLUSTER_MODEL_PATH,
    CLUSTER_REPORT_PATH,
    MODELS_DIR,
    NO2_THRESHOLDS,
    PRESET_SCENARIOS,
    RAW_DATA_DIR,
    RISK_COLORS,
    WATER_ANOMALY_PATH,
    WATER_CLASSIFIER_PATH,
    WATER_FEATURE_COLS,
    WATER_FEATURE_LABELS,
    WATER_REPORT_PATH,
)
from src.risk_clustering import assign_environmental_cluster, load_clustering_artifact
from src.risk_engine import evaluate_community_risk
from src.water_quality import load_water_artifacts, predict_water_quality

# ---------------------------------------------------------------------------
# Page Setup (clean wide layout; sidebar collapsed so landing view shines)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Project Samrakshana",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TIER_COLORS: Dict[str, str] = {
    "Low Risk": "#16A34A",
    "Moderate Risk": "#D97706",
    "Elevated Risk": "#EA580C",
    "High Risk": "#DC2626",
}

BADGE_COLOR: Dict[str, str] = {
    "Low": "green",
    "Moderate": "orange",
    "High": "orange",
    "Critical": "red",
    "Unknown": "gray",
}

SEVERITY_DISPLAY: Dict[str, str] = {
    "info": "Normal",
    "moderate": "Moderate",
    "high": "High",
    "critical": "Critical",
}

# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading environmental intelligence models...")
def load_all_artifacts() -> Dict[str, Any]:
    water_clf, water_anom = load_water_artifacts(WATER_CLASSIFIER_PATH, WATER_ANOMALY_PATH)
    return {
        "air": load_air_artifact(AIR_MODEL_PATH),
        "water_clf": water_clf,
        "water_anom": water_anom,
        "cluster": load_clustering_artifact(CLUSTER_MODEL_PATH),
    }


@st.cache_data(show_spinner=False)
def load_json_report(path_str: str, mtime: float) -> Optional[Dict[str, Any]]:
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _report(path: Path) -> Optional[Dict[str, Any]]:
    return load_json_report(str(path), path.stat().st_mtime if path.exists() else 0.0)


def is_synthetic_fallback() -> bool:
    return (RAW_DATA_DIR / ".sample_data_manifest.json").exists()


# ---------------------------------------------------------------------------
# Session State & Preset Handler
# ---------------------------------------------------------------------------
def _apply_preset(preset_name: str) -> None:
    preset = PRESET_SCENARIOS[preset_name]
    st.session_state["active_preset"] = preset_name
    st.session_state["air_enabled"] = preset["air_enabled"]
    st.session_state["water_enabled"] = preset["water_enabled"]

    for col in AIR_FEATURE_COLS:
        val = preset["air"].get(col)
        if col in ("hour", "day_of_week", "month"):
            st.session_state[f"air_{col}"] = int(val) if val is not None else 0
        else:
            st.session_state[f"air_{col}"] = float(val) if val is not None else 0.0

    for col in WATER_FEATURE_COLS:
        val = preset["water"].get(col)
        if val is None:
            st.session_state[f"water_present_{col}"] = False
        else:
            st.session_state[f"water_present_{col}"] = True
            st.session_state[f"water_{col}"] = float(val)


def _on_scenario_change() -> None:
    selected = st.session_state.get("scenario_selector")
    if selected and selected in PRESET_SCENARIOS:
        _apply_preset(selected)


def _init_session_state(water_medians: Dict[str, float]) -> None:
    if "active_preset" not in st.session_state:
        default = PRESET_SCENARIOS["Normal Day"]
        st.session_state["active_preset"] = "Normal Day"
        st.session_state["scenario_selector"] = "Normal Day"
        st.session_state["air_enabled"] = default["air_enabled"]
        st.session_state["water_enabled"] = default["water_enabled"]
        for col in AIR_FEATURE_COLS:
            val = float(default["air"][col])
            st.session_state[f"air_{col}"] = int(val) if col in ("hour", "day_of_week", "month") else val
        for col in WATER_FEATURE_COLS:
            st.session_state[f"water_present_{col}"] = True
            st.session_state[f"water_{col}"] = float(default["water"].get(col, water_medians.get(col, 0.0)))


# ---------------------------------------------------------------------------
# Sleek, Theme-Aware Plotly Charts
# ---------------------------------------------------------------------------
def _clean_layout(fig: go.Figure, height: int = 280, margin_t: int = 24) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=margin_t, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_hero_gauge(score: Optional[float], risk_level: str) -> go.Figure:
    val = 0.0 if score is None else float(score)
    accent = RISK_COLORS.get(risk_level, "#64748B")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "", "font": {"size": 46, "weight": 700}},
            title={"text": f"<b>{risk_level} risk</b>  ·  0–100 index", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 0, "tickvals": [0, 25, 50, 75, 100]},
                "bar": {"color": accent, "thickness": 0.34},
                "bgcolor": "rgba(148,163,184,0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "rgba(22,163,74,0.22)"},
                    {"range": [25, 50], "color": "rgba(217,119,6,0.22)"},
                    {"range": [50, 75], "color": "rgba(234,88,12,0.22)"},
                    {"range": [75, 100], "color": "rgba(220,38,38,0.24)"},
                ],
                "threshold": {"line": {"color": accent, "width": 4}, "thickness": 0.85, "value": val},
            },
        )
    )
    return _clean_layout(fig, height=270, margin_t=48)


def make_no2_gauge(no2_val: float) -> go.Figure:
    max_axis = max(260.0, float(no2_val) + 30.0)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=no2_val,
            number={"suffix": " µg/m³", "font": {"size": 32}},
            title={"text": "Predicted NO₂", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, max_axis], "tickwidth": 0},
                "bar": {"color": "#0F766E", "thickness": 0.32},
                "bgcolor": "rgba(148,163,184,0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, NO2_THRESHOLDS["moderate"]], "color": "rgba(22,163,74,0.22)"},
                    {"range": [NO2_THRESHOLDS["moderate"], NO2_THRESHOLDS["high"]], "color": "rgba(217,119,6,0.22)"},
                    {"range": [NO2_THRESHOLDS["high"], NO2_THRESHOLDS["severe"]], "color": "rgba(234,88,12,0.22)"},
                    {"range": [NO2_THRESHOLDS["severe"], max_axis], "color": "rgba(220,38,38,0.24)"},
                ],
                "threshold": {"line": {"color": "#DC2626", "width": 3}, "value": NO2_THRESHOLDS["severe"]},
            },
        )
    )
    return _clean_layout(fig, height=250, margin_t=44)


def make_water_gauge(prob: float) -> go.Figure:
    pct = prob * 100.0
    color = "#16A34A" if prob >= 0.65 else ("#D97706" if prob >= 0.45 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 32}},
            title={"text": "Potability probability", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 0},
                "bar": {"color": color, "thickness": 0.32},
                "bgcolor": "rgba(148,163,184,0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(220,38,38,0.22)"},
                    {"range": [30, 45], "color": "rgba(234,88,12,0.22)"},
                    {"range": [45, 65], "color": "rgba(217,119,6,0.22)"},
                    {"range": [65, 100], "color": "rgba(22,163,74,0.22)"},
                ],
                "threshold": {"line": {"color": color, "width": 3}, "value": 50},
            },
        )
    )
    return _clean_layout(fig, height=240, margin_t=44)


def make_anomaly_histogram(anom_report: Dict[str, Any], current_score: Optional[float]) -> go.Figure:
    hist = anom_report["train_score_histogram"]
    edges = hist["edges"]
    counts = hist["counts"]
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(counts))]
    colors = ["#DC2626" if c < 0 else "#0F766E" for c in centers]

    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            marker_color=colors,
            opacity=0.85,
            hovertemplate="Normality score: %{x:.3f}<br>Samples: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color="#DC2626",
        line_width=2,
        annotation_text="Anomaly cutoff",
        annotation_position="top left",
    )
    if current_score is not None:
        fig.add_vline(
            x=float(current_score),
            line_color="#2563EB",
            line_width=3,
            annotation_text=f"Sample ({current_score:.2f})",
            annotation_position="top right",
        )
    fig.update_layout(xaxis_title="Isolation Forest score (negative = anomalous)", yaxis_title="Samples")
    return _clean_layout(fig, height=290, margin_t=30)


def make_pca_plot(cluster_report: Dict[str, Any], cluster_result: Optional[Dict[str, Any]]) -> go.Figure:
    pts = cluster_report["pca_points"]
    df_pts = pd.DataFrame(
        {
            "PC1": pts["x"],
            "PC2": pts["y"],
            "Cluster": [f"C{c} · {t}" for c, t in zip(pts["cluster_id"], pts["risk_tier"])],
            "NO₂ (µg/m³)": pts["no2"],
            "pH dev.": pts["ph_deviation"],
            "Turbidity": pts["turbidity"],
        }
    )
    color_map = {
        f"C{p['cluster_id']} · {p['risk_tier']}": TIER_COLORS.get(p["risk_tier"], "#64748B")
        for p in cluster_report["cluster_profiles"]
    }

    fig = px.scatter(
        df_pts,
        x="PC1",
        y="PC2",
        color="Cluster",
        color_discrete_map=color_map,
        hover_data=["NO₂ (µg/m³)", "pH dev.", "Turbidity"],
        opacity=0.65,
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0)))

    centroids = cluster_report["pca_centroids"]
    fig.add_trace(
        go.Scatter(
            x=[c["x"] for c in centroids],
            y=[c["y"] for c in centroids],
            mode="markers+text",
            text=[f"C{c['cluster_id']}" for c in centroids],
            textposition="top center",
            marker=dict(symbol="diamond", size=11, color="#0F172A", line=dict(width=1.5, color="#FFFFFF")),
            name="Centroids",
        )
    )

    if cluster_result and cluster_result.get("available"):
        fig.add_trace(
            go.Scatter(
                x=[cluster_result["pca_x"]],
                y=[cluster_result["pca_y"]],
                mode="markers+text",
                text=["You are here"],
                textposition="bottom center",
                marker=dict(symbol="star", size=22, color="#FACC15", line=dict(width=2, color="#0F172A")),
                name="Current observation",
                hovertemplate=(
                    f"<b>Current observation</b><br>"
                    f"Cluster {cluster_result['cluster_id']} ({cluster_result['risk_tier']})<br>"
                    f"PC1: {cluster_result['pca_x']:.2f}, PC2: {cluster_result['pca_y']:.2f}<extra></extra>"
                ),
            )
        )

    v = cluster_report["pca_explained_variance_pct"]
    fig.update_layout(
        xaxis_title=f"PC1 ({v['PC1']:.1f}% variance)",
        yaxis_title=f"PC2 ({v['PC2']:.1f}% variance)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return _clean_layout(fig, height=430, margin_t=24)


# ---------------------------------------------------------------------------
# Initialize Artifacts & Session State
# ---------------------------------------------------------------------------
artifacts = load_all_artifacts()
_water_medians = (artifacts["water_clf"] or artifacts["water_anom"] or {}).get("feature_medians", {})
_init_session_state(_water_medians)

air_report = _report(AIR_REPORT_PATH)
water_report = _report(WATER_REPORT_PATH)
cluster_report = _report(CLUSTER_REPORT_PATH)
training_summary = _report(MODELS_DIR / "training_summary.json")

# ---------------------------------------------------------------------------
# Sidebar — Fine-grained sensor controls (kept out of the way until opened)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Sensor controls", icon=":material/tune:", anchor=False)
    st.caption("Toggle stations offline or customize individual readings to test live risk updates.")

    air_enabled = st.toggle("Air sensor station online", key="air_enabled")
    with st.expander("Air readings (UCI schema)", icon=":material/air:", expanded=False):
        air_inputs: Dict[str, Optional[float]] = {}
        for col in AIR_FEATURE_COLS:
            label = AIR_FEATURE_LABELS.get(col, col)
            if col == "hour":
                val = st.slider(label, 0, 23, key=f"air_{col}", disabled=not air_enabled)
                air_inputs[col] = float(val) if air_enabled else None
            elif col == "day_of_week":
                val = st.slider(label, 0, 6, key=f"air_{col}", disabled=not air_enabled)
                air_inputs[col] = float(val) if air_enabled else None
            elif col == "month":
                val = st.slider(label, 1, 12, key=f"air_{col}", disabled=not air_enabled)
                air_inputs[col] = float(val) if air_enabled else None
            else:
                val = st.number_input(
                    label,
                    step=1.0 if col.startswith("PT08") else 0.1,
                    key=f"air_{col}",
                    disabled=not air_enabled,
                )
                air_inputs[col] = float(val) if air_enabled else None

    water_enabled = st.toggle("Water lab data available", key="water_enabled")
    with st.expander("Water chemistry (Kaggle schema)", icon=":material/water_drop:", expanded=False):
        water_inputs: Dict[str, Optional[float]] = {}
        for col in WATER_FEATURE_COLS:
            label = WATER_FEATURE_LABELS.get(col, col)
            present_key = f"water_present_{col}"
            if present_key not in st.session_state:
                st.session_state[present_key] = True
            c_chk, c_val = st.columns([0.22, 0.78], vertical_alignment="bottom")
            with c_chk:
                present = st.checkbox(
                    f"Include {col}",
                    key=present_key,
                    disabled=not water_enabled,
                    label_visibility="collapsed",
                    help=f"Uncheck to leave {col} blank (median-imputed).",
                )
            with c_val:
                val = st.number_input(
                    label,
                    step=0.1 if col in ("ph", "Turbidity", "Chloramines", "Organic_carbon") else 5.0,
                    key=f"water_{col}",
                    disabled=(not water_enabled) or (not present),
                )
            water_inputs[col] = float(val) if (water_enabled and present) else None

    st.caption(
        ":material/database: Synthetic fallback CSVs"
        if is_synthetic_fallback()
        else ":material/verified: Real dataset CSVs"
    )

# ---------------------------------------------------------------------------
# Run Live Inference + Transparent Rule Engine
# ---------------------------------------------------------------------------
air_result = predict_no2(air_inputs if air_enabled else None, artifact=artifacts["air"])
water_result = predict_water_quality(
    water_inputs if water_enabled else None,
    clf_artifact=artifacts["water_clf"],
    anom_artifact=artifacts["water_anom"],
)
cluster_result = assign_environmental_cluster(
    predicted_no2=air_result.get("predicted_no2") if air_result.get("available") else None,
    air_features=air_inputs if air_enabled else None,
    water_features=water_inputs if water_enabled else None,
    artifact=artifacts["cluster"],
)
summary = evaluate_community_risk(air_result, water_result, cluster_result)

# ---------------------------------------------------------------------------
# Minimal, High-Impact Header + Scenario Switcher
# ---------------------------------------------------------------------------
head_l, head_r = st.columns([3.2, 1.0], vertical_alignment="center")
with head_l:
    st.title("Project Samrakshana", icon=":material/eco:", anchor=False)
    st.caption("Community environmental risk intelligence · Open the left sidebar to fine-tune individual sensors.")
with head_r:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge(
            f"{summary.risk_level} risk",
            color=BADGE_COLOR.get(summary.risk_level, "gray"),
            icon=":material/shield:",
        )

if any(v is None for v in artifacts.values()):
    st.error(
        "Missing trained models in `models/`. Run `python scripts/generate_sample_data.py` then `python train_all.py`.",
        title="Model artifacts missing",
        icon=":material/warning:",
    )

scenario_choice = st.segmented_control(
    "Scenario preset",
    options=list(PRESET_SCENARIOS.keys()),
    key="scenario_selector",
    required=True,
    on_change=_on_scenario_change,
    label_visibility="collapsed",
)
if scenario_choice in PRESET_SCENARIOS:
    st.caption(PRESET_SCENARIOS[scenario_choice]["description"])

# ---------------------------------------------------------------------------
# 5 Clean Tabs
# ---------------------------------------------------------------------------
tab_home, tab_air, tab_water, tab_cluster, tab_eval = st.tabs(
    [
        ":material/dashboard: Overview",
        ":material/air: Air",
        ":material/water_drop: Water",
        ":material/scatter_plot: Clusters",
        ":material/analytics: Models & notes",
    ]
)

# ===========================================================================
# TAB 1: Overview — Clean, Executive, Unforgettable
# ===========================================================================
with tab_home:
    score_text = f"{summary.risk_score:.0f} / 100" if summary.risk_score is not None else "N/A"
    with st.container(horizontal=True):
        st.metric("Risk level", summary.risk_level, border=True)
        st.metric("Risk score", score_text, border=True)
        st.metric("Confidence", summary.confidence_level, border=True)
        st.metric("Sensors online", f"{len(summary.available_components)} / 3", border=True)

    col_hero, col_signals = st.columns([1.0, 1.35], gap="medium")

    with col_hero.card("Overall risk index", icon=":material/speed:", caption="Normalized across available sensors", elevated=True):
        st.plotly_chart(
            make_hero_gauge(summary.risk_score, summary.risk_level),
            width="stretch",
            alt=f"Community risk gauge showing {score_text} ({summary.risk_level}).",
        )

    with col_signals.card("Live environmental signals", icon=":material/sensors:", caption="Points contributed to overall risk score", elevated=True):
        bd = summary.component_breakdown
        signals = [
            (
                "Air quality",
                ":material/air:",
                bd.get("air", {}),
                f"{air_result['predicted_no2']:.1f} µg/m³ NO₂" if air_result.get("available") else "Station offline",
            ),
            (
                "Water safety",
                ":material/water_drop:",
                bd.get("water", {}),
                (
                    f"{water_result['potability_prob'] * 100:.0f}% potable · "
                    f"{'Anomaly' if water_result.get('is_anomaly') else 'Normal'}"
                    if water_result.get("available") and water_result.get("potability_prob") is not None
                    else "Lab offline"
                ),
            ),
            (
                "Risk pattern",
                ":material/scatter_plot:",
                bd.get("clustering", {}),
                f"Cluster {cluster_result['cluster_id']} · {cluster_result['risk_tier']}" if cluster_result.get("available") else "Unavailable",
            ),
        ]
        for name, icon, info, reading in signals:
            pts = info.get("points")
            max_pts = float(info.get("max_points", 1.0))
            with st.container(border=True):
                top_l, top_r = st.columns([2.2, 1.2], vertical_alignment="center")
                top_l.markdown(f"{icon} **{name}** — {reading}")
                if pts is not None:
                    top_r.caption(f"**{pts:.0f} / {max_pts:.0f} pts**")
                    st.progress(min(1.0, float(pts) / max(max_pts, 1.0)))
                else:
                    top_r.badge("Offline", color="gray")
                    st.progress(0.0)

    if summary.warnings:
        st.warning(
            "\n".join(f"- {w}" for w in summary.warnings),
            title="Coverage & safety notices",
            icon=":material/warning:",
        )

    col_why, col_act = st.columns([1.6, 1.0], gap="medium")
    with col_why.card("Why this risk level?", icon=":material/gavel:", caption="Exact transparent rules triggered"):
        if summary.triggered_rules:
            rows = [
                {
                    "Signal": r["component"],
                    "Status": SEVERITY_DISPLAY.get(r["severity"], r["severity"]),
                    "Observed": r["observed"],
                    "Points": f"{r['points']:.0f}/{r['max_points']:.0f}",
                    "Reason": r["evidence"],
                }
                for r in summary.triggered_rules
            ]
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt="Triggered rules explaining the current community risk level.",
            )
        else:
            st.info("Enable at least one sensor in the sidebar to compute risk evidence.", icon=":material/info:")

    with col_act.card("Recommended next steps", icon=":material/volunteer_activism:", caption="Screening guidance"):
        for act in summary.recommended_actions:
            st.markdown(f"- {act}")
        st.caption("Screening aid only — confirm alerts with certified air monitors and lab water tests.")

# ===========================================================================
# TAB 2: Air Pollution Predictor
# ===========================================================================
with tab_air:
    if air_result.get("available"):
        c1, c2 = st.columns([1.0, 1.35], gap="medium")
        with c1.card("Predicted NO₂ concentration", icon=":material/air:", caption=air_result["model_name"], elevated=True):
            st.plotly_chart(
                make_no2_gauge(air_result["predicted_no2"]),
                width="stretch",
                alt=f"Predicted NO2 is {air_result['predicted_no2']} micrograms per cubic meter.",
            )
            lo, hi = air_result["estimated_interval"]
            st.caption(f"±1 RMSE range: **{lo:.1f} – {hi:.1f} µg/m³** · WHO 1-hour guideline: **200 µg/m³**")
        with c2.card("Model comparison (lower error is better)", icon=":material/bar_chart:", caption=air_report["split_strategy"] if air_report else ""):
            if air_report:
                cdf = pd.DataFrame(air_report["model_comparison"])
                melt = cdf.melt(id_vars="model", value_vars=["rmse", "mae"], var_name="Metric", value_name="Error")
                melt["Metric"] = melt["Metric"].str.upper()
                fig = px.bar(
                    melt,
                    x="model",
                    y="Error",
                    color="Metric",
                    barmode="group",
                    color_discrete_map={"RMSE": "#0F766E", "MAE": "#38BDF8"},
                )
                fig.update_layout(xaxis_title="", yaxis_title="µg/m³", legend=dict(orientation="h", y=1.12))
                st.plotly_chart(_clean_layout(fig, height=250, margin_t=16), width="stretch", alt="Bar chart comparing RMSE and MAE across air regression models.")
    else:
        st.warning(air_result.get("reason", "Air station offline."), title="Air predictor offline", icon=":material/cloud_off:")

    if air_report:
        p1, p2 = st.columns([1.4, 1.0], gap="medium")
        with p1.card("Actual vs predicted NO₂", icon=":material/show_chart:", caption="Chronological holdout sample"):
            s = air_report["evaluation_samples"]
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=pd.to_datetime(s["timestamps"]), y=s["actual"], name="Actual", line=dict(width=2)))
            fig_ts.add_trace(go.Scatter(x=pd.to_datetime(s["timestamps"]), y=s["predicted"], name="Predicted", line=dict(color="#0F766E", width=2, dash="dot")))
            fig_ts.update_layout(yaxis_title="NO₂ (µg/m³)", legend=dict(orientation="h", y=1.1))
            st.plotly_chart(_clean_layout(fig_ts, height=290, margin_t=16), width="stretch", alt="Time series of actual versus predicted NO2 concentrations.")

        with p2.card("Top sensor drivers", icon=":material/leaderboard:", caption=air_report["best_model"]):
            fi = air_report.get("feature_importances", {})
            fdf = pd.DataFrame([{"Feature": k, "Weight": v} for k, v in fi.items()]).sort_values("Weight")
            fig_fi = px.bar(fdf, x="Weight", y="Feature", orientation="h", color_discrete_sequence=["#0F766E"])
            fig_fi.update_layout(xaxis_title="Relative importance", yaxis_title="")
            st.plotly_chart(_clean_layout(fig_fi, height=290, margin_t=16), width="stretch", alt="Horizontal bar chart of feature importances for NO2 prediction.")

# ===========================================================================
# TAB 3: Water Quality & Anomalies
# ===========================================================================
with tab_water:
    if water_result.get("available"):
        w1, w2 = st.columns([1.0, 1.35], gap="medium")
        with w1.card("Water screening verdict", icon=":material/water_drop:", caption=water_result.get("classifier_name") or "", elevated=True):
            if water_result.get("potability_prob") is not None:
                st.plotly_chart(
                    make_water_gauge(water_result["potability_prob"]),
                    width="stretch",
                    alt=f"Predicted potability probability is {water_result['potability_prob'] * 100:.1f} percent.",
                )
            with st.container(horizontal=True):
                anom_status = "ANOMALY" if water_result.get("is_anomaly") else ("Unusual" if water_result.get("mildly_unusual") else "Normal")
                st.metric("Anomaly flag", anom_status, border=True)
                pct = water_result.get("anomaly_percentile")
                st.metric("Normality pct.", f"{pct:.1f}%" if pct is not None else "N/A", border=True)
        with w2.card("Isolation Forest distribution", icon=":material/radar:", caption="Unsupervised — trained without potability labels"):
            if water_report:
                st.plotly_chart(
                    make_anomaly_histogram(water_report["anomaly_detection"], water_result.get("anomaly_score")),
                    width="stretch",
                    alt="Histogram of Isolation Forest normality scores showing the current water sample.",
                )
    else:
        st.warning(water_result.get("reason", "Water lab offline."), title="Water screening offline", icon=":material/water_damage:")

    if water_report:
        c_roc, c_cm = st.columns([1.25, 0.95], gap="medium")
        with c_roc.card("Classifier ROC curves", icon=":material/ssid_chart:", caption="Discriminative power under noisy labels"):
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.50)", line=dict(color="#94A3B8", dash="dash")))
            for m_name, curve in water_report["roc_curves"].items():
                fig_roc.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines", name=m_name))
            fig_roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", legend=dict(font=dict(size=10)))
            st.plotly_chart(_clean_layout(fig_roc, height=270, margin_t=16), width="stretch", alt="ROC curves comparing water potability classifiers.")

        with c_cm.card("Confusion matrix", icon=":material/grid_on:", caption=water_report["best_model"]):
            cm = water_report["confusion_matrix"]
            fig_cm = px.imshow(
                cm["matrix"],
                x=["Pred 0", "Pred 1"],
                y=["True 0", "True 1"],
                text_auto=True,
                color_continuous_scale="Teal",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(_clean_layout(fig_cm, height=270, margin_t=16), width="stretch", alt="Confusion matrix for the selected water potability classifier.")

        with st.expander("Label noise, class imbalance & why anomaly detection is needed", icon=":material/policy:"):
            for lim in water_report["limitations"]:
                st.markdown(f"- {lim}")

# ===========================================================================
# TAB 4: Environmental Risk Clusters
# ===========================================================================
with tab_cluster:
    if cluster_report:
        left, right = st.columns([1.55, 0.9], gap="medium")
        with left.card("Environmental risk landscape (2D PCA)", icon=":material/scatter_plot:", caption="Gold star marks where the current observation lands", elevated=True):
            st.plotly_chart(
                make_pca_plot(cluster_report, cluster_result),
                width="stretch",
                alt="2D PCA cluster scatter plot highlighting the current observation.",
            )

        with right.card("Assigned pattern", icon=":material/my_location:", caption=f"KMeans · k = {cluster_report['best_k']}", elevated=True):
            if cluster_result.get("available"):
                tier = cluster_result["risk_tier"]
                t_col = "green" if "Low" in tier else ("red" if "High" in tier else "orange")
                st.badge(f"Cluster {cluster_result['cluster_id']} — {tier}", color=t_col, icon=":material/label:")
                st.metric("Severity score", f"{cluster_result['severity_score']:+.3f}", border=True)
                st.markdown("**Key drivers**")
                for d in cluster_result.get("top_risk_drivers", []):
                    st.markdown(f"- {d}")
                if cluster_result.get("partial_features_imputed"):
                    st.caption(f":material/info: Imputed {len(cluster_result['imputed_features'])} missing feature(s) with medians.")
            else:
                st.warning(cluster_result.get("reason", "Unavailable"), icon=":material/warning:")

        k1, k2 = st.columns([0.95, 1.4], gap="medium")
        with k1.card("Cluster count optimization", icon=":material/tune:", caption="Silhouette score across k = 2..6"):
            k_df = pd.DataFrame(cluster_report["k_optimization_table"])
            fig_k = go.Figure(
                go.Scatter(x=k_df["k"], y=k_df["silhouette_score"], mode="lines+markers", line=dict(color="#0F766E", width=2.5), marker=dict(size=9))
            )
            fig_k.add_vline(x=cluster_report["best_k"], line_dash="dash", line_color="#D97706", annotation_text=f"k={cluster_report['best_k']}")
            fig_k.update_layout(xaxis_title="Clusters (k)", yaxis_title="Silhouette score")
            st.plotly_chart(_clean_layout(fig_k, height=260, margin_t=22), width="stretch", alt="Silhouette score line chart across cluster counts 2 to 6.")

        with k2.card("Cluster risk profile (z-scores)", icon=":material/grid_on:", caption="Positive = elevated above dataset average"):
            z_rows = [dict(Cluster=p["cluster_name"], **p["feature_zscores"]) for p in cluster_report["cluster_profiles"]]
            z_df = pd.DataFrame(z_rows).set_index("Cluster")
            fig_z = px.imshow(z_df, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn_r", zmin=-2.0, zmax=3.0)
            st.plotly_chart(_clean_layout(fig_z, height=260, margin_t=16), width="stretch", alt="Heatmap of standardized feature z-scores for each cluster.")

        with st.expander("View full cluster mean-value table & risk tier formula", icon=":material/table_chart:"):
            prof_rows = []
            for p in cluster_report["cluster_profiles"]:
                row = {"Cluster": p["cluster_name"], "Share": f"{p['sample_pct']}%", "Severity": p["severity_score"]}
                for col in CLUSTER_FEATURE_COLS:
                    row[col] = round(p["feature_means"][col], 2)
                prof_rows.append(row)
            st.dataframe(pd.DataFrame(prof_rows), hide_index=True, width="stretch", alt="Mean air and water attribute values per cluster.")
            st.caption(cluster_report["risk_tier_criteria"]["formula"])
    else:
        st.error("Clustering report missing. Run `python train_all.py`.", icon=":material/error:")

# ===========================================================================
# TAB 5: Models & Notes
# ===========================================================================
with tab_eval:
    if is_synthetic_fallback():
        st.info(
            "Currently running on realistic **synthetic fallback CSVs**. Drop official `AirQualityUCI.csv` "
            "and `water_potability.csv` into `data/raw/`, remove `.sample_data_manifest.json`, and run `python train_all.py`.",
            title="Synthetic fallback dataset active",
            icon=":material/database:",
        )

    with st.container(horizontal=True):
        if air_report:
            st.metric("Air regression", air_report["best_model"], f"R² = {air_report['best_metrics']['r2']:.3f}", delta_color="off", border=True)
        if water_report:
            st.metric("Water classifier", water_report["best_model"], f"AUC = {water_report['best_metrics']['roc_auc']:.3f}", delta_color="off", border=True)
        if cluster_report:
            st.metric("Clustering", f"KMeans (k={cluster_report['best_k']})", f"Sil = {cluster_report['best_metrics']['silhouette_score']:.3f}", delta_color="off", border=True)
        if training_summary:
            st.metric("Training runtime", f"{training_summary['completed_in_seconds']} s", border=True)

    c_a, c_w = st.columns(2, gap="medium")
    with c_a.card("Air model metrics", icon=":material/air:", caption="UCI Air Quality schema"):
        if air_report:
            st.dataframe(pd.DataFrame(air_report["model_comparison"]), hide_index=True, width="stretch", alt="Regression metrics table for air quality models.")
    with c_w.card("Water model metrics", icon=":material/water_drop:", caption="Kaggle Water Potability schema"):
        if water_report:
            st.dataframe(pd.DataFrame(water_report["model_comparison"]), hide_index=True, width="stretch", alt="Classification metrics table for water quality models.")

    with st.card("Methodology, caveats & responsible use", icon=":material/shield:", caption="Key limitations across all three components"):
        notes = []
        if air_report:
            notes.extend(air_report["limitations"][:2])
        if water_report:
            notes.extend(water_report["limitations"][:2])
        if cluster_report:
            notes.append(cluster_report["limitations"][0])
        for n in notes:
            st.markdown(f"- {n}")
        st.caption(
            "Disclaimer: Outputs are decision-support screening indicators, never a substitute for certified "
            "regulatory air monitors or microbiological laboratory water testing."
        )
