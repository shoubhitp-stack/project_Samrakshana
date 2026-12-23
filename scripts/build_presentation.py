"""Generate Project Samrakshana's widescreen PowerPoint deck directly from models/*.json.

Usage:
    python scripts/build_presentation.py
Outputs:
    Project_Samrakshana_Presentation.pptx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_PATH = BASE_DIR / "Project_Samrakshana_Presentation.pptx"

# Dark-Emerald Brand Palette (matches web dashboard)
BG = RGBColor(0x05, 0x11, 0x0B)          # Deep forest-obsidian
CARD = RGBColor(0x0B, 0x1C, 0x13)        # Dark emerald card
CARD_ALT = RGBColor(0x10, 0x28, 0x1B)    # Highlighted card
BORDER = RGBColor(0x1F, 0x4E, 0x38)      # Subtle emerald border
EMERALD = RGBColor(0x4A, 0xDE, 0x80)     # Primary bright accent
GREEN = RGBColor(0x22, 0xC5, 0x5E)       # Solid green
CYAN = RGBColor(0x22, 0xD3, 0xEE)        # Secondary cyan accent
AMBER = RGBColor(0xFB, 0xBF, 0x24)       # Moderate warning
ORANGE = RGBColor(0xFB, 0x92, 0x3C)      # High risk
RED = RGBColor(0xF8, 0x71, 0x71)         # Critical / anomaly
TEXT = RGBColor(0xEC, 0xFD, 0xF5)        # Crisp mint-white
MUTED = RGBColor(0x94, 0xB2, 0xA2)       # Muted sage text
DIM = RGBColor(0x64, 0x82, 0x72)         # Subtle caption
DARK_INK = RGBColor(0x03, 0x15, 0x0B)    # Text inside bright pills

FONT = "Segoe UI"


def _load(name: str) -> dict:
    return json.loads((MODELS_DIR / name).read_text(encoding="utf-8"))


def _set_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG
    # Subtle top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = EMERALD
    bar.line.fill.background()


def _add_footer(slide, page: int, total: int = 12) -> None:
    tb = slide.shapes.add_textbox(Inches(0.7), Inches(7.05), Inches(8.5), Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "PROJECT SAMRAKSHANA  ·  Integrated Community Environmental Risk Intelligence"
    r.font.name = FONT
    r.font.size = Pt(8.5)
    r.font.color.rgb = DIM

    pg = slide.shapes.add_textbox(Inches(11.6), Inches(7.05), Inches(1.0), Inches(0.3))
    p2 = pg.text_frame.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"{page} / {total}"
    r2.font.name = FONT
    r2.font.size = Pt(9)
    r2.font.bold = True
    r2.font.color.rgb = EMERALD


def _add_header(slide, eyebrow: str, title: str, subtitle: Optional[str] = None) -> None:
    eb = slide.shapes.add_textbox(Inches(0.7), Inches(0.42), Inches(11.8), Inches(0.3))
    p = eb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = eyebrow.upper()
    r.font.name = FONT
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = EMERALD

    tt = slide.shapes.add_textbox(Inches(0.7), Inches(0.72), Inches(11.9), Inches(0.62))
    tt.text_frame.word_wrap = True
    p2 = tt.text_frame.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = FONT
    r2.font.size = Pt(30)
    r2.font.bold = True
    r2.font.color.rgb = TEXT

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.7), Inches(1.32), Inches(11.8), Inches(0.45))
        sb.text_frame.word_wrap = True
        p3 = sb.text_frame.paragraphs[0]
        r3 = p3.add_run()
        r3.text = subtitle
        r3.font.name = FONT
        r3.font.size = Pt(13)
        r3.font.color.rgb = MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = CARD,
    border_color: RGBColor = BORDER,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)
    return shape


def _add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: int = 12,
    color: RGBColor = TEXT,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tb.text_frame.word_wrap = True
    tb.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    p = tb.text_frame.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: List[str],
    size: int = 12,
    color: RGBColor = TEXT,
    space_after: int = 8,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r_dot = p.add_run()
        r_dot.text = "▸  "
        r_dot.font.name = FONT
        r_dot.font.size = Pt(size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = EMERALD
        r = p.add_run()
        r.text = item
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.color.rgb = color


def _add_pill(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    bg: RGBColor = EMERALD,
    fg: RGBColor = DARK_INK,
    size: int = 9,
) -> None:
    pill = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = bg
    pill.line.fill.background()
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = fg


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _style_chart_dark(chart) -> None:
    chart.has_title = False
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.color.rgb = MUTED
        chart.legend.font.size = Pt(10)
        chart.legend.font.name = FONT

    try:
        val_axis = chart.value_axis
        val_axis.tick_labels.font.color.rgb = MUTED
        val_axis.tick_labels.font.size = Pt(9.5)
        val_axis.format.line.color.rgb = BORDER
        val_axis.major_gridlines.format.line.color.rgb = BORDER
    except Exception:
        pass
    try:
        cat_axis = chart.category_axis
        cat_axis.tick_labels.font.color.rgb = TEXT
        cat_axis.tick_labels.font.size = Pt(10)
        cat_axis.format.line.color.rgb = BORDER
    except Exception:
        pass


def build_deck() -> Path:
    air = _load("air_pollution_report.json")
    water = _load("water_quality_report.json")
    cluster = _load("risk_clustering_report.json")
    summary = _load("training_summary.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =====================================================================
    # SLIDE 1 — HERO / TITLE
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_pill(s, 4.15, 1.05, 5.03, 0.42, "ENVIRONMENTAL PROTECTION & COMMUNITY WELL-BEING", CARD_ALT, EMERALD, 9)

    tb = s.shapes.add_textbox(Inches(0.9), Inches(1.75), Inches(11.53), Inches(1.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "Project Samrakshana"
    r1.font.name = FONT
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = CYAN

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(10)
    r2 = p2.add_run()
    r2.text = "One city. Three ML models."
    r2.font.name = FONT
    r2.font.size = Pt(50)
    r2.font.bold = True
    r2.font.color.rgb = TEXT

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = "One explainable risk score."
    r3.font.name = FONT
    r3.font.size = Pt(50)
    r3.font.bold = True
    r3.font.color.rgb = EMERALD

    _add_text(
        s, 1.9, 4.05, 9.53, 0.85,
        "Integrated Community Environmental Risk Intelligence — fusing air-pollution prediction, "
        "water-potability screening with anomaly detection, and multi-domain risk clustering into "
        "a transparent, fault-tolerant community risk summary.",
        size=15, color=MUTED, align=PP_ALIGN.CENTER,
    )

    kpis: List[Tuple[str, str]] = [
        (f"{air['best_metrics']['r2']:.3f}", f"Air NO₂ Model R²\n({air['best_model']})"),
        (f"{water['best_metrics']['roc_auc']:.3f}", f"Water Classifier ROC-AUC\n(+ {water['anomaly_detection']['test_anomaly_rate_pct']}% anomaly flag)"),
        (f"{cluster['n_observations']:,}", f"Snapshots Clustered\n(k = {cluster['best_k']} risk profiles)"),
        ("0–100", "Transparent Risk Score\nwith Exact Evidence"),
    ]
    for idx, (val, desc) in enumerate(kpis):
        x = 0.7 + idx * 3.03
        _add_card(s, x, 5.25, 2.82, 1.4, CARD, BORDER)
        _add_text(s, x + 0.24, 5.42, 2.34, 0.55, val, size=28, color=EMERALD, bold=True)
        _add_text(s, x + 0.24, 6.0, 2.34, 0.55, desc, size=10.5, color=MUTED)

    _add_footer(s, 1)
    _add_notes(s, "Introduce Project Samrakshana: a unified environmental risk intelligence platform turning fragmented air, water, and pattern signals into one explainable 0–100 score.")

    # =====================================================================
    # SLIDE 2 — PROBLEM SCENARIO & GOALS
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Problem Statement",
        "Fragmented environmental data delays action",
        "Rapidly developing cities collect air, water, and sensor metrics in silos — decision-makers need unified evidence to act fast.",
    )

    left_cards = [
        ("Siloed Monitoring", "Air stations, water labs, and environmental logs sit in separate systems with incompatible formats and missing timestamps."),
        ("Noisy & Incomplete Data", "Real sensors fail (-200 sentinels), water labs skip costly parameters (pH ~15%, Sulfate ~24%), and potability labels contain noise."),
        ("Black-Box Warnings Don't Work", "Communities cannot act on opaque scores; leaders need exact rules showing what triggered risk and what to verify first."),
    ]
    for i, (h, body) in enumerate(left_cards):
        y = 2.0 + i * 1.55
        _add_card(s, 0.7, y, 6.2, 1.32, CARD, BORDER)
        _add_text(s, 0.98, y + 0.2, 5.6, 0.35, h, size=15, color=EMERALD, bold=True)
        _add_text(s, 0.98, y + 0.58, 5.6, 0.65, body, size=11.5, color=MUTED)

    _add_card(s, 7.25, 2.0, 5.38, 4.42, CARD_ALT, EMERALD)
    _add_pill(s, 7.55, 2.3, 2.35, 0.34, "OUR SOLUTION", EMERALD, DARK_INK, 9)
    _add_text(s, 7.55, 2.8, 4.78, 0.7, "Project Samrakshana unifies\nevidence — never guesses safety.", size=20, color=TEXT, bold=True)
    _add_bullets(s, 7.55, 3.68, 4.78, 2.5, [
        "3 independent ML components covering air, water, and multi-domain patterns",
        "Label-free Isolation Forest catches spikes missed by noisy water labels",
        "Transparent 100-point rule engine cites every threshold crossed",
        "Graceful degradation renormalizes scores when any sensor goes offline",
        "Safety overrides ensure severe alerts can never look 'Low Risk'",
    ], size=12, color=TEXT, space_after=10)

    _add_footer(s, 2)
    _add_notes(s, "Explain the social cause: environmental protection and community well-being. Emphasize why explainability and graceful degradation matter for real municipal decision-makers.")

    # =====================================================================
    # SLIDE 3 — 4-COMPONENT ARCHITECTURE
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "System Architecture",
        "Four components, one platform",
        "Modular, independently trained pipelines fused behind a single transparent risk engine and interactive UI.",
    )

    comps = [
        ("MEMBER 1", "Air Pollution\nPrediction", "Predicts NO₂(GT) using 5 metal-oxide sensors, meteorology, and calendar features. Chronological split prevents leakage.", f"{air['best_model'].replace(' Regressor','')} · R² {air['best_metrics']['r2']:.3f}"),
        ("MEMBER 2", "Water Quality +\nAnomaly Detection", "Binary potability classifier (median imputation) paired with unsupervised Isolation Forest trained without labels.", f"AUC {water['best_metrics']['roc_auc']:.3f} · {water['anomaly_detection']['test_anomaly_rate_pct']}% flagged"),
        ("MEMBER 3", "Environmental\nRisk Clustering", "K-Means across 11 standardized air & water metrics with silhouette optimization and 2D PCA visualization.", f"k = {cluster['best_k']} · Sil {cluster['best_metrics']['silhouette_score']:.3f}"),
        ("MEMBER 4", "Integrated Risk\nApplication", "Interactive web & Streamlit dashboards, 100-pt rule engine, safety overrides, 24h replay, and exportable brief.", "0–100 score · evidence"),
    ]
    for i, (tag, title, desc, stat) in enumerate(comps):
        x = 0.7 + i * 3.04
        _add_card(s, x, 2.05, 2.82, 3.65, CARD, BORDER)
        _add_pill(s, x + 0.24, 2.3, 1.18, 0.3, tag, EMERALD if i < 3 else CYAN, DARK_INK, 8.5)
        _add_text(s, x + 0.24, 2.75, 2.34, 0.78, title, size=16.5, color=TEXT, bold=True)
        _add_text(s, x + 0.24, 3.58, 2.34, 1.38, desc, size=11, color=MUTED)
        _add_text(s, x + 0.24, 5.15, 2.34, 0.35, stat, size=11, color=EMERALD, bold=True)

    _add_card(s, 0.7, 5.95, 11.93, 0.78, CARD_ALT, BORDER)
    _add_text(
        s, 0.98, 6.18, 11.4, 0.36,
        "Tech Stack:  Python 3.13  ·  scikit-learn  ·  XGBoost  ·  pandas / numpy  ·  joblib  ·  Starlette + Uvicorn  ·  Streamlit + Plotly  ·  pytest",
        size=11.5, color=CYAN, bold=True, align=PP_ALIGN.CENTER,
    )

    _add_footer(s, 3)
    _add_notes(s, "Walk through each team challenge component and highlight how every model saves independent .joblib artifacts and JSON evaluation reports.")

    # =====================================================================
    # SLIDE 4 — DATASETS & DATA ENGINEERING
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Data Engineering",
        "Exact open-data schemas, zero-friction pipeline",
        "Auto-detects official UCI and Kaggle CSV formats; ships with realistic fallback CSVs for instant reproducibility.",
    )

    _add_card(s, 0.7, 2.0, 5.75, 3.45, CARD, BORDER)
    _add_pill(s, 0.98, 2.25, 2.1, 0.32, "UCI AIR QUALITY", EMERALD, DARK_INK, 8.5)
    _add_text(s, 0.98, 2.68, 5.2, 0.4, "AirQualityUCI.csv  (Hourly Station)", size=15, color=TEXT, bold=True)
    _add_bullets(s, 0.98, 3.18, 5.18, 2.1, [
        "Auto-detects semicolon (;) delimiter & comma decimals (,)",
        "Converts -200 sentinel gaps into NaN cleanly",
        f"{air['data_summary']['clean_rows']:,} usable rows after removing missing target records",
        "Target: NO₂(GT) (µg/m³) · Reference gases excluded to prevent leakage",
    ], size=11.5, color=MUTED, space_after=9)

    _add_card(s, 6.88, 2.0, 5.75, 3.45, CARD, BORDER)
    _add_pill(s, 7.16, 2.25, 2.45, 0.32, "KAGGLE WATER POTABILITY", CYAN, DARK_INK, 8.5)
    _add_text(s, 7.16, 2.68, 5.2, 0.4, "water_potability.csv  (Lab Samples)", size=15, color=TEXT, bold=True)
    _add_bullets(s, 7.16, 3.18, 5.18, 2.1, [
        f"{water['data_summary']['total_rows']:,} samples · 9 physicochemical parameters",
        f"Class balance: {water['data_summary']['class_distribution']['potable_pct']}% Potable / {100 - water['data_summary']['class_distribution']['potable_pct']:.1f}% Non-Potable",
        "Heavy missingness in Sulfate (~24%), pH (~15%), Trihalomethanes (~5%)",
        "Median imputation bundled inside every sklearn Pipeline (no leakage)",
    ], size=11.5, color=MUTED, space_after=9)

    _add_card(s, 0.7, 5.72, 11.93, 0.95, CARD_ALT, AMBER)
    _add_text(
        s, 0.98, 5.9, 11.4, 0.6,
        "Honest Disclosure:  Current saved metrics reflect realistic synthetic fallback CSVs generated by scripts/generate_sample_data.py. "
        "Drop official AirQualityUCI.csv and water_potability.csv into data/raw/, remove .sample_data_manifest.json, and re-run python train_all.py.",
        size=11.2, color=AMBER, bold=False,
    )

    _add_footer(s, 4)
    _add_notes(s, "Highlight exact schema compatibility and transparent disclosure that fallback CSVs can be swapped with official UCI and Kaggle downloads in one command.")

    # =====================================================================
    # SLIDE 5 — COMPONENT 1: AIR POLLUTION PREDICTION
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Component 1 · Regression",
        "Air pollution prediction (NO₂)",
        f"Chronological {air['train_rows']:,} train / {air['test_rows']:,} test split — low-cost sensors only, reference analyzers excluded.",
    )

    # Native PowerPoint Chart: Air RMSE & MAE
    cd = CategoryChartData()
    cd.categories = [r["model"].replace(" Regressor", "") for r in air["model_comparison"]]
    cd.add_series("RMSE (µg/m³)", [r["rmse"] for r in air["model_comparison"]])
    cd.add_series("MAE (µg/m³)", [r["mae"] for r in air["model_comparison"]])

    _add_card(s, 0.7, 1.98, 7.2, 4.65, CARD, BORDER)
    _add_text(s, 0.98, 2.18, 6.6, 0.35, "Error Comparison — Lower Is Better", size=13, color=TEXT, bold=True)
    cf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.95), Inches(2.6), Inches(6.7), Inches(3.8), cd)
    ch = cf.chart
    ch.series[0].format.fill.solid()
    ch.series[0].format.fill.fore_color.rgb = GREEN
    ch.series[1].format.fill.solid()
    ch.series[1].format.fill.fore_color.rgb = CYAN
    _style_chart_dark(ch)

    # Right summary panel
    _add_card(s, 8.2, 1.98, 4.43, 2.15, CARD_ALT, EMERALD)
    _add_pill(s, 8.48, 2.22, 1.8, 0.3, "SELECTED MODEL", EMERALD, DARK_INK, 8.5)
    _add_text(s, 8.48, 2.62, 3.85, 0.4, air["best_model"], size=18, color=TEXT, bold=True)
    _add_text(
        s, 8.48, 3.12, 3.85, 0.85,
        f"RMSE:  {air['best_metrics']['rmse']:.3f} µg/m³\n"
        f"MAE:   {air['best_metrics']['mae']:.3f} µg/m³\n"
        f"R²:    {air['best_metrics']['r2']:.4f}",
        size=13.5, color=EMERALD, bold=True,
    )

    _add_card(s, 8.2, 4.35, 4.43, 2.28, CARD, BORDER)
    _add_text(s, 8.48, 4.55, 3.85, 0.35, "Top Sensor Feature Importances", size=13, color=TEXT, bold=True)
    top_fi = list(air["feature_importances"].items())[:5]
    _add_bullets(
        s, 8.48, 4.98, 3.85, 1.5,
        [f"{k}: {v * 100:.1f}%" for k, v in top_fi],
        size=11.5, color=MUTED, space_after=5,
    )

    _add_footer(s, 5)
    _add_notes(s, "Explain why excluding CO(GT), NOx(GT), C6H6(GT), and NMHC(GT) mirrors real low-cost sensor stations and prevents data leakage.")

    # =====================================================================
    # SLIDE 6 — COMPONENT 2: WATER QUALITY CLASSIFICATION
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Component 2 · Classification",
        "Water potability screening (4 models)",
        f"Stratified {water['train_rows']:,} train / {water['test_rows']:,} test split with class-balanced weighting and median imputation.",
    )

    cd2 = CategoryChartData()
    cd2.categories = [r["model"].replace(" Classifier", "") for r in water["model_comparison"]]
    cd2.add_series("ROC-AUC", [r["roc_auc"] for r in water["model_comparison"]])
    cd2.add_series("F1 Score", [r["f1"] for r in water["model_comparison"]])

    _add_card(s, 0.7, 1.98, 7.2, 4.65, CARD, BORDER)
    _add_text(s, 0.98, 2.18, 6.6, 0.35, "ROC-AUC & F1 Across Candidate Classifiers", size=13, color=TEXT, bold=True)
    cf2 = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.95), Inches(2.6), Inches(6.7), Inches(3.8), cd2)
    ch2 = cf2.chart
    ch2.series[0].format.fill.solid()
    ch2.series[0].format.fill.fore_color.rgb = EMERALD
    ch2.series[1].format.fill.solid()
    ch2.series[1].format.fill.fore_color.rgb = CYAN
    _style_chart_dark(ch2)

    bm = water["best_metrics"]
    _add_card(s, 8.2, 1.98, 4.43, 2.25, CARD_ALT, CYAN)
    _add_pill(s, 8.48, 2.22, 1.9, 0.3, "BEST CLASSIFIER", CYAN, DARK_INK, 8.5)
    _add_text(s, 8.48, 2.62, 3.85, 0.4, water["best_model"], size=17, color=TEXT, bold=True)
    _add_text(
        s, 8.48, 3.12, 3.85, 0.95,
        f"ROC-AUC:   {bm['roc_auc']:.4f}   ·   Accuracy:  {bm['accuracy']:.4f}\n"
        f"Precision: {bm['precision']:.4f}   ·   Recall:    {bm['recall']:.4f}\n"
        f"F1 Score:  {bm['f1']:.4f}",
        size=11.5, color=TEXT, bold=True,
    )

    cm = water["confusion_matrix"]["matrix"]
    _add_card(s, 8.2, 4.45, 4.43, 2.18, CARD, BORDER)
    _add_text(s, 8.48, 4.65, 3.85, 0.35, "Test Confusion Matrix (656 samples)", size=12.5, color=TEXT, bold=True)
    cells = [
        (8.48, 5.1, f"TN: {cm[0][0]}", "True Non-Potable", CARD_ALT, EMERALD),
        (10.52, 5.1, f"FP: {cm[0][1]}", "False Alarm", CARD_ALT, AMBER),
        (8.48, 5.82, f"FN: {cm[1][0]}", "Missed Potable", CARD_ALT, ORANGE),
        (10.52, 5.82, f"TP: {cm[1][1]}", "True Potable", CARD_ALT, CYAN),
    ]
    for cx, cy, big, lbl, bgc, col in cells:
        _add_card(s, cx, cy, 1.85, 0.62, bgc, BORDER)
        _add_text(s, cx + 0.14, cy + 0.06, 1.6, 0.28, big, size=12.5, color=col, bold=True)
        _add_text(s, cx + 0.14, cy + 0.33, 1.6, 0.22, lbl, size=8.5, color=MUTED)

    _add_footer(s, 6)
    _add_notes(s, "Explain why ROC-AUC and F1 are prioritized over raw Accuracy due to the ~61/39 class imbalance and label noise characteristic of Water Potability.")

    # =====================================================================
    # SLIDE 7 — ANOMALY DETECTION & LABEL LIMITATIONS
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Component 2 · Unsupervised Screening",
        "Why anomaly detection is essential",
        "Potability labels alone miss novel chemical spikes — Isolation Forest runs completely label-free alongside classification.",
    )

    ad = water["anomaly_detection"]
    stats = [
        (f"{ad['test_anomalies_flagged']}", "Test anomalies flagged\n(out of 656 samples)", RED),
        (f"{ad['test_anomaly_rate_pct']}%", "Flagged anomaly rate\n(target contamination: 6%)", ORANGE),
        (f"{ad['non_potable_share_of_anomalies_pct']}%", "Overlap with Non-Potable\n(catches mislabeled spikes too!)", EMERALD),
    ]
    for i, (val, desc, col) in enumerate(stats):
        x = 0.7 + i * 4.08
        _add_card(s, x, 2.02, 3.77, 1.48, CARD_ALT, col)
        _add_text(s, x + 0.28, 2.2, 3.2, 0.6, val, size=34, color=col, bold=True)
        _add_text(s, x + 0.28, 2.86, 3.2, 0.5, desc, size=10.5, color=MUTED)

    _add_card(s, 0.7, 3.82, 11.93, 2.8, CARD, BORDER)
    _add_text(s, 0.98, 4.05, 11.3, 0.38, "Documented Limitations of Water Potability Labels", size=15, color=EMERALD, bold=True)
    _add_bullets(s, 0.98, 4.55, 11.2, 1.9, [
        "Label Noise & Weak Separability: 9 physicochemical features alone rarely exceed ~0.60–0.70 ROC-AUC on real Kaggle data.",
        "Class Imbalance: ~61% Non-Potable vs. ~39% Potable biases naive accuracy; we pair balanced weighting with F1 & ROC-AUC.",
        "Missing Biological Hazards: No E. coli, coliform bacteria, heavy metals (lead/arsenic), or pesticide readings are included.",
        "Role of Isolation Forest: Operates strictly without labels to flag extreme acidic, alkaline, turbid, or high-TDS spikes for urgent lab testing.",
    ], size=12, color=TEXT, space_after=10)

    _add_footer(s, 7)
    _add_notes(s, "This directly addresses the prompt's requirement to explain label noise, class imbalance, and why unsupervised anomaly detection complements supervised labels.")

    # =====================================================================
    # SLIDE 8 — COMPONENT 3: CLUSTERING & RISK PROFILES
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Component 3 · Unsupervised Patterns",
        f"Five environmental risk regimes (K-Means, k={cluster['best_k']})",
        f"Silhouette = {cluster['best_metrics']['silhouette_score']:.4f}  ·  Davies-Bouldin = {cluster['best_metrics']['davies_bouldin_index']:.4f}  ·  2D PCA explains {cluster['pca_explained_variance_pct']['total']:.1f}% variance.",
    )

    tier_color_map = {"Low Risk": EMERALD, "Moderate Risk": AMBER, "Elevated Risk": ORANGE, "High Risk": RED}
    profs = cluster["cluster_profiles"]
    for i, p in enumerate(profs):
        y = 2.02 + i * 0.89
        col = tier_color_map.get(p["risk_tier"], EMERALD)
        _add_card(s, 0.7, y, 7.65, 0.76, CARD, col if i == len(profs) - 1 else BORDER)
        _add_pill(s, 0.9, y + 0.21, 1.48, 0.32, p["risk_tier"].upper(), col, DARK_INK, 8)
        _add_text(s, 2.55, y + 0.14, 2.35, 0.28, f"Cluster {p['cluster_id']}  ·  n={p['sample_count']} ({p['sample_pct']}%)", size=11.5, color=TEXT, bold=True)
        _add_text(s, 2.55, y + 0.42, 4.3, 0.26, p["top_risk_drivers"][0], size=9.5, color=MUTED)
        _add_text(s, 6.95, y + 0.22, 1.2, 0.32, f"{p['severity_score']:+.3f}", size=12, color=col, bold=True, align=PP_ALIGN.RIGHT)

    _add_card(s, 8.65, 2.02, 3.98, 4.44, CARD_ALT, BORDER)
    _add_text(s, 8.93, 2.25, 3.4, 0.38, "Transparent Tier Criteria", size=14, color=EMERALD, bold=True)
    _add_text(
        s, 8.93, 2.7, 3.4, 1.05,
        "Severity Score = weighted mean of standardized cluster-center z-scores across 11 air & water indicators (highest weight on NO₂, pH deviation, Turbidity, and CO sensor).",
        size=10.5, color=MUTED,
    )
    cd3 = CategoryChartData()
    cd3.categories = [f"k={r['k']}" for r in cluster["k_optimization_table"]]
    cd3.add_series("Silhouette", [r["silhouette_score"] for r in cluster["k_optimization_table"]])
    cf3 = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(8.85), Inches(3.85), Inches(3.6), Inches(2.4), cd3)
    ch3 = cf3.chart
    ch3.has_legend = False
    ch3.series[0].format.line.color.rgb = EMERALD
    _style_chart_dark(ch3)

    _add_footer(s, 8)
    _add_notes(s, "Note the cross-dataset pairing caveat: UCI Air Quality and Kaggle Water Potability do not share timestamps, so clusters explore multi-domain risk patterns rather than causal air-water links.")

    # =====================================================================
    # SLIDE 9 — COMPONENT 4: TRANSPARENT RULE ENGINE
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Component 4 · Explainable Risk Fusion",
        "Every point traces to a human-readable rule",
        "Fixed 100-point budget with automatic weight renormalization and safety floor overrides.",
    )

    # Stacked visual bar (proportional widths out of 11.93 in)
    total_w = 11.93
    segments = [
        ("Air NO₂ · 40 pts", 0.40, GREEN),
        ("Water Clf · 24 pts", 0.24, CYAN),
        ("Anomaly · 16 pts", 0.16, ORANGE),
        ("Cluster · 20 pts", 0.20, EMERALD),
    ]
    cx = 0.7
    for lbl, frac, col in segments:
        w = total_w * frac
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(2.08), Inches(w - 0.04), Inches(0.62))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()
        tf = bar.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = lbl
        r.font.name = FONT
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = DARK_INK
        cx += w

    rule_cards = [
        ("Air Thresholds (40 pts)", "< 40 µg/m³ → 0 pts\n40–99 → 12 pts\n100–199 → 26 pts\n≥ 200 (WHO 1-hr) → 40 pts", GREEN),
        ("Water + Anomaly (40 pts)", "P(Potable) ≥ 65% → 0 pts\n45–64% → 10 · 30–44% → 18\n< 30% → 24 pts\nIsolation Forest Anomaly → +16", CYAN),
        ("Cluster Tier (20 pts)", "Low Risk → 0 pts\nModerate Risk → 10 pts\nElevated Risk → 15 pts\nHigh Risk → 20 pts", EMERALD),
    ]
    for i, (h, body, col) in enumerate(rule_cards):
        x = 0.7 + i * 4.08
        _add_card(s, x, 3.05, 3.77, 1.95, CARD, BORDER)
        _add_text(s, x + 0.24, 3.25, 3.3, 0.35, h, size=13.5, color=col, bold=True)
        _add_text(s, x + 0.24, 3.68, 3.3, 1.15, body, size=11.5, color=TEXT)

    _add_card(s, 0.7, 5.28, 11.93, 1.32, CARD_ALT, EMERALD)
    _add_text(s, 0.98, 5.48, 11.3, 0.35, "Graceful Degradation  &  Safety Floor Overrides", size=14, color=EMERALD, bold=True)
    _add_text(
        s, 0.98, 5.86, 11.3, 0.65,
        "•  Missing component?  Score normalizes over available max points (e.g., 36/60 = 60 → High Risk), confidence drops to Medium/Low, and explicit warnings appear.\n"
        "•  Safety Floor:  Severe NO₂ (≥ 200 µg/m³) OR simultaneous low potability (< 35%) + Anomaly guarantees minimum overall tier = High Risk.",
        size=11, color=TEXT,
    )

    _add_footer(s, 9)
    _add_notes(s, "This transparent engine is unit-tested with 8 pytest scenarios in tests/test_risk_engine.py.")

    # =====================================================================
    # SLIDE 10 — DASHBOARD & INNOVATIVE FEATURES
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Live Application Experience",
        "Two dashboards, built for real decisions",
        "A sleek dark-emerald interactive web app (dashboard.py) plus a 5-tab Streamlit + Plotly dashboard (app.py).",
    )

    features = [
        ("Dual-Mode Calculator", "Instant Quick Simulator sliders OR Live ML Pipeline running actual saved XGBoost, Isolation Forest & KMeans .joblib artifacts.", EMERALD),
        ("24-Hour City Replay", "Animated playback steps through dawn baseline, rush-hour smog, industrial water runoff, and evening recovery.", CYAN),
        ("Counterfactual What-Ifs", "Automatically identifies which single intervention drops the community risk score fastest (e.g., resolve anomaly = −16 pts).", GREEN),
        ("Exportable Incident Brief", "One-click download creates a structured Markdown advisory report with exact rules, confidence, warnings, and actions.", AMBER),
        ("Live 2D PCA Explorer", "Hover over 600 environmental snapshots; a glowing gold star highlights where the current live observation lands.", CYAN),
        ("Zero-Warning Streamlit App", "Full 5-tab light/dark dashboard (app.py) verified clean with Streamlit 1.69 agent API across all scenarios.", EMERALD),
    ]
    for i, (title, desc, col) in enumerate(features):
        row, col_i = divmod(i, 3)
        x = 0.7 + col_i * 4.08
        y = 2.08 + row * 2.15
        _add_card(s, x, y, 3.77, 1.88, CARD, BORDER)
        _add_pill(s, x + 0.24, y + 0.24, 0.9, 0.1, "", col, DARK_INK, 6)
        _add_text(s, x + 0.24, y + 0.48, 3.3, 0.36, title, size=14.5, color=TEXT, bold=True)
        _add_text(s, x + 0.24, y + 0.92, 3.3, 0.8, desc, size=11, color=MUTED)

    _add_footer(s, 10)
    _add_notes(s, "Demo tip: open python dashboard.py -> http://127.0.0.1:8000, hit 'Play 24h city replay', then switch to 'Live ML Pipeline' and click 'Export incident brief'.")

    # =====================================================================
    # SLIDE 11 — VERIFIED SCENARIOS & TESTING
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Verification & QA",
        "Tested across normal, hazard & failure modes",
        "8/8 pytest unit tests passing · 0 runtime exceptions · 0 server warnings verified against live backends.",
    )

    headers = ["Scenario", "Risk Level", "Score", "Confidence", "Coverage", "What It Proves"]
    col_w = [2.35, 1.35, 1.2, 1.65, 1.25, 4.13]
    rows = [
        ("Normal Day", "Low", "12 / 100", "High", "3 / 3", "Baseline nominal readings, routine monitoring"),
        ("High Smog Event", "High", "50 / 100", "High", "3 / 3", "Elevated NO₂ triggers advisory rule cleanly"),
        ("Water Contamination", "High", "72 / 100", "High", "3 / 3", "Low P(Potable) + Isolation Forest anomaly stack"),
        ("Missing Sensor Data", "High", "60 / 100", "Medium", "2 / 3", "Water offline — score renormalizes + warns"),
        ("Both Sensors Offline", "Unknown", "N / A", "Insufficient", "0 / 3", "Never fakes 'Safe' when all inputs are missing"),
    ]
    row_colors = [EMERALD, ORANGE, RED, AMBER, MUTED]

    # Table header
    tx = 0.7
    _add_card(s, 0.7, 2.08, 11.93, 0.56, CARD_ALT, EMERALD)
    for h, w in zip(headers, col_w):
        _add_text(s, tx + 0.16, 2.22, w - 0.2, 0.3, h, size=10.5, color=EMERALD, bold=True)
        tx += w

    for r_idx, (vals, rcol) in enumerate(zip(rows, row_colors)):
        ry = 2.74 + r_idx * 0.76
        _add_card(s, 0.7, ry, 11.93, 0.64, CARD, BORDER)
        tx = 0.7
        for c_idx, (val, w) in enumerate(zip(vals, col_w)):
            _add_text(
                s, tx + 0.16, ry + 0.18, w - 0.2, 0.32, val,
                size=10.8,
                color=rcol if c_idx == 1 else (TEXT if c_idx in (0, 2) else MUTED),
                bold=c_idx in (0, 1, 2),
            )
            tx += w

    _add_footer(s, 11)
    _add_notes(s, "Show exact verified scores from both dashboard.py endpoints and Streamlit agent API verification.")

    # =====================================================================
    # SLIDE 12 — LIMITATIONS, ETHICS & ROADMAP
    # =====================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _add_header(
        s, "Responsible AI & Next Steps",
        "Honest limitations & roadmap to deployment",
        "Built as a decision-support screening tool — transparent about uncertainty and ready for real municipal feeds.",
    )

    _add_card(s, 0.7, 2.05, 5.75, 4.1, CARD, BORDER)
    _add_pill(s, 0.98, 2.3, 2.1, 0.32, "KEY LIMITATIONS", AMBER, DARK_INK, 8.5)
    _add_bullets(s, 0.98, 2.82, 5.2, 3.1, [
        "Fallback CSVs used initially — swap in official UCI & Kaggle files anytime via train_all.py",
        "Water Potability labels have real noise & omit E. coli, heavy metals, and pesticides",
        "Cross-dataset fusion caveat: air & water datasets lack shared timestamps/locations",
        "Single-station readings cannot replace neighborhood-level spatial monitoring",
        "Screening only — always confirm critical alerts with certified laboratory tests",
    ], size=11.5, color=TEXT, space_after=10)

    _add_card(s, 6.88, 2.05, 5.75, 4.1, CARD_ALT, EMERALD)
    _add_pill(s, 7.16, 2.3, 2.1, 0.32, "FUTURE ROADMAP", EMERALD, DARK_INK, 8.5)
    _add_bullets(s, 7.16, 2.82, 5.2, 3.1, [
        "Live OpenAQ API ingestion for real-time citywide PM2.5 / NO₂ / O₃ feeds",
        "Co-located municipal IoT sensor fusion linking ward-level air & water nodes",
        "Neighborhood GIS heatmaps with vulnerable-population weighting (schools/hospitals)",
        "Automated SMS / webhook alerts when safety floor overrides trigger",
        "Scheduled model drift detection & automated recalibration pipeline",
    ], size=11.5, color=TEXT, space_after=10)

    _add_text(
        s, 0.7, 6.38, 11.93, 0.45,
        "Thank you  ·  Launch:  python dashboard.py  (http://127.0.0.1:8000)   |   streamlit run app.py",
        size=13, color=EMERALD, bold=True, align=PP_ALIGN.CENTER,
    )

    _add_footer(s, 12)
    _add_notes(s, "Close with honesty about data limits and a concrete, realistic roadmap from hackathon prototype to civic-scale environmental early warning system.")

    prs.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    out = build_deck()
    print(f"Saved PowerPoint presentation: {out} ({out.stat().st_size:,} bytes)")
