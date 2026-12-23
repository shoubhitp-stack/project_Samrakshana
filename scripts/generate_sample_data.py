"""Generate realistic synthetic fallback datasets matching exact open-data schemas.

Schemas matched:
1. UCI Air Quality (AirQualityUCI.csv)
   - Source: https://archive.ics.uci.edu/dataset/360/air+quality
   - Semicolon delimiter (;), comma decimal separator (,), -200 sentinel for missing values
   - Exact header: Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);NOx(GT);
     PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;

2. Kaggle Water Potability (water_potability.csv)
   - Source: https://www.kaggle.com/datasets/adityakadiwal/water-potability
   - Comma delimiter (,), dot decimal separator (.), NaN for missing values
   - Exact header: ph,Hardness,Solids,Chloramines,Sulfate,Conductivity,Organic_carbon,
     Trihalomethanes,Turbidity,Potability

Run this script directly:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
NOTICE_PATH = RAW_DIR / ".sample_data_manifest.json"


def _fmt_eu(val: float, decimals: int = 1) -> str:
    """Format float using comma decimal separator as in official AirQualityUCI.csv."""
    if np.isnan(val):
        return "-200"
    if decimals == 0:
        return str(int(round(val)))
    return f"{val:.{decimals}f}".replace(".", ",")


def generate_air_quality(n_hours: int = 2400, seed: int = 42) -> Path:
    """Generate synthetic hourly air quality data matching exact AirQualityUCI.csv format."""
    rng = np.random.default_rng(seed)
    start = datetime(2024, 3, 10, 18, 0, 0)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]

    hours = np.array([t.hour for t in timestamps], dtype=float)
    dows = np.array([t.weekday() for t in timestamps], dtype=float)
    day_idx = np.arange(n_hours, dtype=float) / 24.0

    # Diurnal traffic peaks (morning ~8-9am, evening ~18-20pm) + weekday effect
    morning_peak = np.exp(-0.5 * ((hours - 8.5) / 2.2) ** 2)
    evening_peak = np.exp(-0.5 * ((hours - 19.0) / 2.6) ** 2)
    weekend_factor = np.where(dows >= 5, 0.72, 1.0)
    seasonal_wave = 1.0 + 0.25 * np.cos(2 * np.pi * (day_idx - 20) / 180.0)

    # Synoptic weather episodes (multi-day stagnation increases pollutants)
    episode = np.zeros(n_hours)
    e = 0.0
    for i in range(n_hours):
        e = 0.94 * e + rng.normal(0.0, 0.22)
        episode[i] = e
    episode = np.clip(episode, -1.2, 2.4)

    traffic = (0.35 + 1.05 * morning_peak + 1.25 * evening_peak) * weekend_factor * seasonal_wave
    traffic = np.clip(traffic + 0.28 * episode + rng.normal(0, 0.14, n_hours), 0.15, None)

    # Meteorology
    temp = (
        18.0
        + 7.0 * np.sin(2 * np.pi * (day_idx - 10) / 180.0)
        + 5.5 * np.sin(2 * np.pi * (hours - 8) / 24.0)
        + rng.normal(0, 1.8, n_hours)
    )
    rh = np.clip(
        58.0 - 1.3 * (temp - 18.0) + 10.0 * np.cos(2 * np.pi * (hours - 4) / 24.0) + rng.normal(0, 6.0, n_hours),
        15.0,
        94.0,
    )
    # Approximate Magnus absolute humidity proxy consistent with UCI AH range (0.3 - 2.2)
    sat_vp = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
    ah = np.clip((sat_vp * (rh / 100.0) * 2.1674) / (273.15 + temp) * 0.1, 0.25, 2.25)

    # Reference pollutant concentrations (target: NO2(GT))
    co_gt = np.clip(0.4 + 1.65 * traffic + 0.25 * np.maximum(episode, 0) + rng.normal(0, 0.35, n_hours), 0.1, 11.9)
    nmhc_gt = np.clip(45.0 + 140.0 * traffic + rng.normal(0, 35.0, n_hours), 10.0, 1150.0)
    c6h6_gt = np.clip(1.2 + 7.2 * traffic + rng.normal(0, 1.6, n_hours), 0.2, 58.0)
    nox_gt = np.clip(40.0 + 175.0 * traffic + 25.0 * np.maximum(episode, 0) + rng.normal(0, 32.0, n_hours), 12.0, 1300.0)

    # NO2(GT): strong physical dependence on traffic, stagnation, temperature inversion, humidity
    inversion_boost = np.where((hours >= 18) | (hours <= 6), 14.0, 0.0)
    no2_gt = np.clip(
        26.0
        + 68.0 * traffic
        + 18.0 * np.maximum(episode, -0.5)
        + 0.45 * temp
        + 0.18 * rh
        + inversion_boost
        + rng.normal(0, 13.0, n_hours),
        10.0,
        340.0,
    )

    # Inject a few realistic high-smog events (~2% of hours) so extreme bands appear
    smog_idx = rng.choice(n_hours, size=max(10, int(0.025 * n_hours)), replace=False)
    no2_gt[smog_idx] = np.clip(no2_gt[smog_idx] + rng.uniform(75.0, 145.0, size=len(smog_idx)), 180.0, 360.0)
    co_gt[smog_idx] = np.clip(co_gt[smog_idx] + rng.uniform(1.8, 4.2, size=len(smog_idx)), 3.0, 11.9)

    # Low-cost metal-oxide sensor responses (realistic cross-sensitivities & drift)
    pt08_s1_co = np.clip(690.0 + 195.0 * co_gt + 2.1 * no2_gt + 4.5 * (rh - 50.0) + rng.normal(0, 48.0, n_hours), 620.0, 2100.0)
    pt08_s2_nmhc = np.clip(480.0 + 39.0 * c6h6_gt + 3.2 * no2_gt + rng.normal(0, 52.0, n_hours), 380.0, 2200.0)
    # As in the real UCI Air Quality sensor, PT08.S3(NOx) is *inversely* related to NOx/NO2
    pt08_s3_nox = np.clip(1520.0 - 4.3 * no2_gt - 0.55 * nox_gt + 2.2 * temp + rng.normal(0, 62.0, n_hours), 320.0, 2600.0)
    pt08_s4_no2 = np.clip(820.0 + 6.4 * no2_gt + 11.5 * temp + 3.8 * rh + rng.normal(0, 58.0, n_hours), 550.0, 2800.0)
    pt08_s5_o3 = np.clip(460.0 + 4.8 * no2_gt + 120.0 * traffic + 1.5 * (rh - 45.0) + rng.normal(0, 72.0, n_hours), 260.0, 2500.0)

    # Inject UCI-style -200 missing value sentinels
    def inject_missing(arr: np.ndarray, rate: float) -> np.ndarray:
        out = arr.copy()
        mask = rng.random(len(out)) < rate
        out[mask] = np.nan
        return out

    co_gt = inject_missing(co_gt, 0.10)
    nmhc_gt = inject_missing(nmhc_gt, 0.55)  # Real UCI dataset misses NMHC heavily
    c6h6_gt = inject_missing(c6h6_gt, 0.04)
    nox_gt = inject_missing(nox_gt, 0.10)
    no2_gt = inject_missing(no2_gt, 0.10)
    pt08_s1_co = inject_missing(pt08_s1_co, 0.04)
    pt08_s2_nmhc = inject_missing(pt08_s2_nmhc, 0.04)
    pt08_s3_nox = inject_missing(pt08_s3_nox, 0.04)
    pt08_s4_no2 = inject_missing(pt08_s4_no2, 0.04)
    pt08_s5_o3 = inject_missing(pt08_s5_o3, 0.04)
    temp = inject_missing(temp, 0.04)
    rh = inject_missing(rh, 0.04)
    ah = inject_missing(ah, 0.04)

    out_path = RAW_DIR / "AirQualityUCI.csv"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);"
        "NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
    )
    lines = [header]
    for i, ts in enumerate(timestamps):
        date_str = ts.strftime("%d/%m/%Y")
        time_str = ts.strftime("%H.%M.%S")
        row = ";".join(
            [
                date_str,
                time_str,
                _fmt_eu(co_gt[i], 1),
                _fmt_eu(pt08_s1_co[i], 0),
                _fmt_eu(nmhc_gt[i], 0),
                _fmt_eu(c6h6_gt[i], 1),
                _fmt_eu(pt08_s2_nmhc[i], 0),
                _fmt_eu(nox_gt[i], 0),
                _fmt_eu(pt08_s3_nox[i], 0),
                _fmt_eu(no2_gt[i], 0),
                _fmt_eu(pt08_s4_no2[i], 0),
                _fmt_eu(pt08_s5_o3[i], 0),
                _fmt_eu(temp[i], 1),
                _fmt_eu(rh[i], 1),
                _fmt_eu(ah[i], 4),
                "",
                "",
            ]
        )
        lines.append(row + "\n")

    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def generate_water_potability(n_samples: int = 3276, seed: int = 42) -> Path:
    """Generate synthetic water potability data matching exact Kaggle CSV schema."""
    rng = np.random.default_rng(seed + 101)

    # Realistic baseline distributions matching Kaggle Water Potability summary stats
    ph = np.clip(rng.normal(7.08, 1.48, n_samples), 0.2, 13.8)
    hardness = np.clip(rng.normal(196.4, 32.8, n_samples), 47.0, 323.0)
    solids = np.clip(rng.normal(22014.0, 8600.0, n_samples), 320.0, 56000.0)
    chloramines = np.clip(rng.normal(7.12, 1.58, n_samples), 0.35, 13.2)
    sulfate = np.clip(rng.normal(333.8, 41.2, n_samples), 129.0, 481.0)
    conductivity = np.clip(rng.normal(426.2, 80.5, n_samples), 181.0, 753.0)
    organic_carbon = np.clip(rng.normal(14.28, 3.31, n_samples), 2.2, 28.3)
    trihalomethanes = np.clip(rng.normal(66.4, 16.1, n_samples), 0.7, 124.0)
    turbidity = np.clip(rng.normal(3.97, 0.78, n_samples), 1.45, 6.74)

    # Subtle nonlinear potability logit (WHO-like bands + realistic label noise)
    ph_penalty = -0.55 * np.maximum(np.abs(ph - 7.1) - 0.85, 0.0) ** 1.35
    solids_penalty = -0.45 * np.maximum((solids - 23000.0) / 10000.0, 0.0) ** 1.3
    sulfate_penalty = -0.40 * np.maximum((sulfate - 350.0) / 45.0, 0.0) ** 1.25
    chlor_penalty = -0.32 * np.maximum(np.abs(chloramines - 6.8) - 1.6, 0.0)
    turb_penalty = -0.50 * np.maximum(turbidity - 4.1, 0.0) ** 1.3
    thm_penalty = -0.30 * np.maximum((trihalomethanes - 72.0) / 20.0, 0.0)
    org_penalty = -0.22 * np.maximum((organic_carbon - 16.0) / 4.0, 0.0)
    hard_interaction = -0.18 * np.where((hardness > 235) & (solids > 26000), 1.0, 0.0)

    # Tune intercept for ~39% potable rate (matching real Kaggle Water Potability imbalance)
    logit = (
        0.55
        + ph_penalty
        + solids_penalty
        + sulfate_penalty
        + chlor_penalty
        + turb_penalty
        + thm_penalty
        + org_penalty
        + hard_interaction
        + rng.normal(0.0, 0.85, n_samples)  # Realistic unmeasured factor / label noise
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    potability = (prob >= np.quantile(prob, 0.61)).astype(int)

    # Inject ~5% extreme contamination / sensor-fault anomalies for IsolationForest
    n_anom = int(0.05 * n_samples)
    anom_idx = rng.choice(n_samples, size=n_anom, replace=False)
    half = n_anom // 2
    # Acidic/chemical spike cluster
    acid_idx = anom_idx[:half]
    ph[acid_idx] = rng.uniform(0.5, 4.2, size=len(acid_idx))
    solids[acid_idx] = rng.uniform(42000.0, 61000.0, size=len(acid_idx))
    sulfate[acid_idx] = rng.uniform(455.0, 560.0, size=len(acid_idx))
    turbidity[acid_idx] = rng.uniform(6.2, 8.9, size=len(acid_idx))
    chloramines[acid_idx] = rng.uniform(11.0, 14.2, size=len(acid_idx))
    # Alkaline/disinfection byproduct spike cluster
    alk_idx = anom_idx[half:]
    ph[alk_idx] = rng.uniform(10.2, 13.5, size=len(alk_idx))
    trihalomethanes[alk_idx] = rng.uniform(105.0, 142.0, size=len(alk_idx))
    organic_carbon[alk_idx] = rng.uniform(22.5, 31.0, size=len(alk_idx))
    conductivity[alk_idx] = rng.uniform(640.0, 810.0, size=len(alk_idx))
    # Most extreme anomalies are non-potable, with a small fraction mislabeled to illustrate label noise
    potability[anom_idx] = (rng.random(n_anom) < 0.12).astype(int)

    df = pd.DataFrame(
        {
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity,
            "Potability": potability,
        }
    )

    # Inject realistic missing rates matching Kaggle Water Potability
    df.loc[rng.random(n_samples) < 0.15, "ph"] = np.nan
    df.loc[rng.random(n_samples) < 0.238, "Sulfate"] = np.nan
    df.loc[rng.random(n_samples) < 0.049, "Trihalomethanes"] = np.nan

    out_path = RAW_DIR / "water_potability.csv"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate realistic fallback CSVs for Project Samrakshana.")
    parser.add_argument("--air-rows", type=int, default=2400, help="Number of hourly rows for AirQualityUCI.csv")
    parser.add_argument("--water-rows", type=int, default=3276, help="Number of samples for water_potability.csv")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    air_path = generate_air_quality(n_hours=args.air_rows, seed=args.seed)
    water_path = generate_water_potability(n_samples=args.water_rows, seed=args.seed)

    manifest = {
        "is_synthetic_fallback": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "air_rows": args.air_rows,
        "water_rows": args.water_rows,
        "seed": args.seed,
        "note": (
            "Synthetic fallback CSVs matching exact UCI Air Quality and Kaggle Water Potability schemas. "
            "Drop real CSVs into data/raw/ and re-run train_all.py to switch to real observations."
        ),
    }
    NOTICE_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Generated fallback Air Quality CSV : {air_path} ({args.air_rows} rows)")
    print(f"Generated fallback Water CSV       : {water_path} ({args.water_rows} rows)")
    print(f"Wrote manifest                     : {NOTICE_PATH}")


if __name__ == "__main__":
    main()
