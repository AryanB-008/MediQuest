"""Data ingestion (Open-Meteo Weather & Air Quality) and IDSP-grounded synthetic hospital operations pipeline."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from .config import (
    AILMENT_PROFILES,
    AILMENTS,
    CITY_PROFILES,
    DEPARTMENTS,
    HIERARCHY_TREE,
    HOSPITAL_LOCATION,
    WARD_BEDS,
    WARDS,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def pm25_to_indian_aqi(pm25: float) -> float:
    """Convert PM2.5 (ug/m3) to CPCB India National AQI scale using piecewise linear breakpoints."""
    if pd.isna(pm25) or pm25 < 0:
        return 80.0
    breakpoints = [
        (0.0, 30.0, 0.0, 50.0),
        (30.0, 60.0, 51.0, 100.0),
        (60.0, 90.0, 101.0, 200.0),
        (90.0, 120.0, 201.0, 300.0),
        (120.0, 250.0, 301.0, 400.0),
        (250.0, 500.0, 401.0, 500.0),
    ]
    for c_low, c_high, i_low, i_high in breakpoints:
        if pm25 <= c_high:
            return round(((i_high - i_low) / (c_high - c_low)) * (pm25 - c_low) + i_low, 1)
    return 500.0


def fetch_open_meteo_weather_and_aqi(
    start_date: str = "2023-01-01",
    end_date: Optional[str] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch real daily historical weather and air quality for Lucknow, UP from Open-Meteo APIs (CC BY 4.0).
    Caches locally to data/raw/lucknow_weather_aqi.csv.
    """
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_RAW_DIR / "lucknow_weather_aqi.csv"
    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"])
        if len(df) > 365:
            return df

    if end_date is None:
        # Open-Meteo archive typically lags by ~5 days
        end_date = (date.today() - timedelta(days=5)).isoformat()

    lat = HOSPITAL_LOCATION["latitude"]
    lon = HOSPITAL_LOCATION["longitude"]

    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean",
        "timezone": "Asia/Kolkata",
    }

    aqi_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aqi_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "pm2_5,pm10",
        "timezone": "Asia/Kolkata",
    }

    w_resp = requests.get(weather_url, params=weather_params, timeout=30)
    w_resp.raise_for_status()
    w_json = w_resp.json()["daily"]
    weather_df = pd.DataFrame(
        {
            "date": pd.to_datetime(w_json["time"]),
            "temp_mean": w_json["temperature_2m_mean"],
            "temp_max": w_json["temperature_2m_max"],
            "temp_min": w_json["temperature_2m_min"],
            "rainfall_mm": w_json["precipitation_sum"],
            "humidity_pct": w_json["relative_humidity_2m_mean"],
        }
    )

    a_resp = requests.get(aqi_url, params=aqi_params, timeout=30)
    a_resp.raise_for_status()
    a_json = a_resp.json()["hourly"]
    aqi_hourly = pd.DataFrame(
        {
            "time": pd.to_datetime(a_json["time"]),
            "pm2_5": a_json["pm2_5"],
            "pm10": a_json["pm10"],
        }
    )
    aqi_hourly["date"] = aqi_hourly["time"].dt.floor("D")
    aqi_daily = (
        aqi_hourly.groupby("date", as_index=False)
        .agg(pm2_5=("pm2_5", "mean"), pm10=("pm10", "mean"))
    )

    merged = weather_df.merge(aqi_daily, on="date", how="left")
    merged = merged.sort_values("date").reset_index(drop=True)
    # Fill any minor boundary NaNs via forward/backward interpolation
    for col in ["temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "pm2_5", "pm10"]:
        merged[col] = merged[col].interpolate(limit_direction="both")
    merged["rainfall_mm"] = merged["rainfall_mm"].clip(lower=0.0)
    merged["aqi"] = merged["pm2_5"].apply(pm25_to_indian_aqi)
    merged["data_source"] = "Open-Meteo Historical Weather & Air Quality API (CC BY 4.0)"

    merged.to_csv(cache_path, index=False)
    return merged


def _indian_calendar_signals(dates: pd.Series) -> pd.DataFrame:
    """Create calendar & Indian public-holiday / festival seasonal signals."""
    dow = dates.dt.day_of_week  # 0=Mon, 6=Sun
    month = dates.dt.month
    day = dates.dt.day
    doy = dates.dt.day_of_year

    # Major Indian festival / travel / air-quality event windows (approx fixed/lunar windows across 2023-2026)
    is_holi_window = ((month == 3) & (day.between(6, 26))).astype(int)
    is_diwali_window = (((month == 10) & (day >= 20)) | ((month == 11) & (day <= 16))).astype(int)
    is_monsoon = month.isin([7, 8, 9]).astype(int)
    is_post_monsoon = month.isin([10, 11]).astype(int)
    is_winter = month.isin([12, 1, 2]).astype(int)
    is_peak_summer = month.isin([4, 5, 6]).astype(int)

    # OPD day-of-week factor: Monday rebound (+26%), Tue-Fri normal-high, Sat moderate, Sun lower OPD
    dow_opd_factor = dow.map(
        {0: 1.24, 1: 1.10, 2: 1.06, 3: 1.05, 4: 1.04, 5: 0.94, 6: 0.57}
    )

    return pd.DataFrame(
        {
            "dow": dow,
            "month": month,
            "day_of_year": doy,
            "is_weekend": (dow >= 5).astype(int),
            "is_sunday": (dow == 6).astype(int),
            "is_monday": (dow == 0).astype(int),
            "is_holi_window": is_holi_window,
            "is_diwali_window": is_diwali_window,
            "is_monsoon": is_monsoon,
            "is_post_monsoon": is_post_monsoon,
            "is_winter": is_winter,
            "is_peak_summer": is_peak_summer,
            "dow_opd_factor": dow_opd_factor,
        }
    )


def generate_synthetic_hospital_operations(
    weather_df: pd.DataFrame,
    seed: int = 42,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate an IDSP-structured synthetic hospital operations dataset driven by real Open-Meteo weather & AQI.
    Clearly separates syndromic ('S'-form leading indicators) from presumptive ('P'-form ailment arrivals)
    and simulates daily inpatient admissions/discharges across wards via each ailment's LOS distribution.
    """
    rng = np.random.default_rng(seed)
    df = weather_df.copy().sort_values("date").reset_index(drop=True)
    cal = _indian_calendar_signals(df["date"])
    df = pd.concat([df, cal], axis=1)

    n = len(df)
    # Multi-year gradual demand growth (~6.5%/yr mirroring UP CAG district hospital OPD growth trend)
    years_elapsed = np.arange(n) / 365.25
    secular_growth = 1.0 + 0.065 * years_elapsed

    # Exogenous rolling drivers (lags reflecting vector incubation, pollution lag, etc.)
    rain_7d = df["rainfall_mm"].rolling(7, min_periods=1).sum()
    rain_14d_lag5 = df["rainfall_mm"].shift(5).fillna(0).rolling(14, min_periods=1).sum()
    humidity_7d_lag3 = df["humidity_pct"].shift(3).bfill().rolling(7, min_periods=1).mean()
    aqi_3d_lag2 = df["aqi"].shift(2).bfill().rolling(3, min_periods=1).mean()
    temp_min_3d_lag2 = df["temp_min"].shift(2).bfill().rolling(3, min_periods=1).mean()
    temp_max_3d = df["temp_max"].rolling(3, min_periods=1).mean()

    # Latent epidemic waves (slow AR(1) seasonal outbreak multipliers so surges cluster realistically)
    def ar1_wave(phi: float, sigma: float) -> np.ndarray:
        z = np.zeros(n)
        for t in range(1, n):
            z[t] = phi * z[t - 1] + rng.normal(0, sigma)
        return np.exp(np.clip(z, -0.35, 0.55))

    febrile_wave = ar1_wave(0.92, 0.055)
    resp_wave = ar1_wave(0.90, 0.050)
    gi_wave = ar1_wave(0.85, 0.045)

    # 1. Generate IDSP 'S'-Form Syndromic Surveillance Signals (community/triage leading indicators)
    # These spike 3-6 days BEFORE hospital presumptive ('P'-form) visit surges!
    s_febrile_rate = (
        42.0
        * secular_growth
        * febrile_wave
        * (1.0 + 0.0042 * np.clip(rain_14d_lag5.values - 15.0, 0, 180))
        * (1.0 + 0.006 * np.clip(humidity_7d_lag3.values - 62.0, 0, 35))
        * (1.0 + 0.35 * df["is_monsoon"].values + 0.28 * df["is_post_monsoon"].values)
    )
    s_ari_rate = (
        36.0
        * secular_growth
        * resp_wave
        * (1.0 + 0.0028 * np.clip(aqi_3d_lag2.values - 110.0, 0, 360))
        * (1.0 + 0.018 * np.clip(16.0 - temp_min_3d_lag2.values, 0, 14))
        * (1.0 + 0.25 * df["is_winter"].values + 0.22 * df["is_diwali_window"].values)
    )
    s_gi_rate = (
        28.0
        * secular_growth
        * gi_wave
        * (1.0 + 0.022 * np.clip(temp_max_3d.values - 35.0, 0, 12))
        * (1.0 + 0.004 * np.clip(rain_7d.values - 25.0, 0, 160))
        * (1.0 + 0.22 * df["is_peak_summer"].values + 0.18 * df["is_monsoon"].values)
    )

    df["S_Acute_Febrile_Syndrome"] = rng.poisson(np.clip(s_febrile_rate, 5, 400))
    df["S_ARI_ILI_Syndrome"] = rng.poisson(np.clip(s_ari_rate, 5, 400))
    df["S_Acute_Diarrheal_Syndrome"] = rng.poisson(np.clip(s_gi_rate, 5, 300))
    df["S_Ped_Febrile_Syndrome"] = rng.poisson(np.clip(0.55 * s_febrile_rate, 3, 250))
    df["S_Ped_ARI_Syndrome"] = rng.poisson(np.clip(0.58 * s_ari_rate, 3, 250))
    df["S_Injury_Trauma_Syndrome"] = rng.poisson(
        np.clip(
            22.0
            * secular_growth
            * (1.0 + 0.005 * np.clip(df["rainfall_mm"].values, 0, 60))
            * (1.0 + 0.22 * df["is_holi_window"].values + 0.16 * df["is_diwali_window"].values),
            5,
            120,
        )
    )

    # 2. Lagged Syndromic Rolling Indicators (3-6 days ahead leading signal -> drives hospital OPD & admissions)
    s_feb_lead = df["S_Acute_Febrile_Syndrome"].shift(3).bfill().rolling(4, min_periods=1).mean()
    s_ari_lead = df["S_ARI_ILI_Syndrome"].shift(2).bfill().rolling(4, min_periods=1).mean()
    s_gi_lead = df["S_Acute_Diarrheal_Syndrome"].shift(2).bfill().rolling(3, min_periods=1).mean()
    s_ped_feb_lead = df["S_Ped_Febrile_Syndrome"].shift(3).bfill().rolling(4, min_periods=1).mean()
    s_ped_ari_lead = df["S_Ped_ARI_Syndrome"].shift(2).bfill().rolling(4, min_periods=1).mean()
    s_trauma_lead = df["S_Injury_Trauma_Syndrome"].shift(1).bfill().rolling(3, min_periods=1).mean()

    dow_opd = df["dow_opd_factor"].values
    # Trauma has flatter weekend drop (ER/accident arrivals stay active on weekends)
    dow_trauma = np.where(df["is_sunday"].values == 1, 0.92, np.where(df["is_monday"].values == 1, 1.12, 1.02))

    # Presumptive Ailment ('P'-form) OPD Arrivals
    mu_febrile = (12.0 * secular_growth + 0.98 * s_feb_lead.values) * dow_opd
    mu_resp = (10.0 * secular_growth + 0.94 * s_ari_lead.values) * dow_opd
    mu_gi = (8.0 * secular_growth + 0.88 * s_gi_lead.values) * dow_opd
    mu_ped_feb = (6.5 * secular_growth + 0.92 * s_ped_feb_lead.values) * dow_opd
    mu_ped_ari = (5.5 * secular_growth + 0.90 * s_ped_ari_lead.values) * dow_opd
    mu_trauma = (5.0 * secular_growth + 0.86 * s_trauma_lead.values) * dow_trauma

    # Overdispersed Negative Binomial (Poisson-Gamma mixture) for realistic hospital count variance
    def negbin_sample(mu: np.ndarray, dispersion: float = 28.0) -> np.ndarray:
        gamma_rate = rng.gamma(shape=dispersion, scale=mu / dispersion)
        return rng.poisson(np.clip(gamma_rate, 1.0, 1000.0))

    df["Febrile_Viral"] = negbin_sample(mu_febrile, 32.0)
    df["Respiratory_Infection"] = negbin_sample(mu_resp, 30.0)
    df["Gastrointestinal"] = negbin_sample(mu_gi, 34.0)
    df["Pediatric_Fever_Viral"] = negbin_sample(mu_ped_feb, 28.0)
    df["Pediatric_Respiratory"] = negbin_sample(mu_ped_ari, 28.0)
    df["Trauma_Fracture"] = negbin_sample(mu_trauma, 24.0)

    # Hierarchical aggregation (guaranteed coherent bottom-up totals)
    for dept, ailments in HIERARCHY_TREE.items():
        df[dept] = df[ailments].sum(axis=1)
    df["Total"] = df[DEPARTMENTS].sum(axis=1)

    # 3. Simulate Two-Stage Inpatient Admissions & LOS Bed Occupancy by Ward
    # Track active beds per ward and remaining-LOS cohort matrix
    max_los = 10
    ward_cohorts: Dict[str, np.ndarray] = {w: np.zeros(max_los + 1, dtype=float) for w in WARDS}
    # Warm-start initial steady occupancy (~57% NITI Aayog baseline)
    for w in WARDS:
        init_occ = WARD_BEDS[w] * 0.56
        # Distribute across remaining LOS 1..5
        for d in range(1, 6):
            ward_cohorts[w][d] = init_occ / 5.0

    occ_records: List[Dict[str, float]] = []
    for t in range(n):
        row = df.iloc[t]
        day_stats: Dict[str, float] = {"date": row["date"]}

        # Advance 1 day: patients with remaining LOS == 1 discharge today
        for w in WARDS:
            discharges = ward_cohorts[w][1]
            ward_cohorts[w][1:max_los] = ward_cohorts[w][2 : max_los + 1]
            ward_cohorts[w][max_los] = 0.0
            day_stats[f"discharges_{w}"] = round(float(discharges), 2)

        # New admissions from today's ailment arrivals
        ward_new_admits = {w: 0.0 for w in WARDS}
        for ailment in AILMENTS:
            prof = AILMENT_PROFILES[ailment]
            arrivals_a = float(row[ailment])
            # Slight stochasticity around admission rate
            admits_a = float(rng.binomial(int(max(arrivals_a, 0)), prof.p_admit))
            day_stats[f"admits_{ailment}"] = admits_a
            icu_admits = admits_a * prof.icu_escalation_share
            primary_admits = admits_a - icu_admits

            ward_new_admits[prof.primary_ward] += primary_admits
            ward_new_admits["ICU_HDU"] += icu_admits

            los_probs = np.array(prof.los_distribution, dtype=float)
            los_probs /= los_probs.sum()
            for d_idx, prob in enumerate(los_probs, start=1):
                ward_cohorts[prof.primary_ward][d_idx] += primary_admits * prob
                ward_cohorts["ICU_HDU"][d_idx] += icu_admits * prob

        total_occ = 0.0
        for w in WARDS:
            occ_w = float(ward_cohorts[w][1:].sum())
            day_stats[f"admits_{w}"] = round(ward_new_admits[w], 2)
            day_stats[f"occ_{w}"] = round(occ_w, 2)
            day_stats[f"util_{w}"] = round(100.0 * occ_w / WARD_BEDS[w], 1)
            total_occ += occ_w
        day_stats["occ_Total_Beds"] = round(total_occ, 2)
        day_stats["util_Total_Beds"] = round(100.0 * total_occ / sum(WARD_BEDS.values()), 1)
        occ_records.append(day_stats)

    occ_df = pd.DataFrame(occ_records)
    full_df = df.merge(occ_df, on="date", how="left")

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(DATA_PROCESSED_DIR / "hospital_daily_operations.csv", index=False)

    # Also produce a compact summary of the latest ward cohorts for live state initialization
    latest_cohorts = {
        w: [round(float(x), 3) for x in ward_cohorts[w][1:]]
        for w in WARDS
    }
    cohort_df = pd.DataFrame(latest_cohorts)
    cohort_df.insert(0, "remaining_los_days", list(range(1, max_los + 1)))
    if save:
        cohort_df.to_csv(DATA_PROCESSED_DIR / "latest_ward_cohorts.csv", index=False)

    return full_df, cohort_df


def fetch_open_meteo_future_forecast(
    horizon_days: int = 14,
    force_refresh: bool = False,
    city_key: str = "lucknow",
) -> Optional[pd.DataFrame]:
    """
    Fetch live 14-day weather & air-quality forecast for a selected Indian city profile
    from Open-Meteo Forecast APIs. Caches locally for 6 hours and falls back cleanly if offline.
    """
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    safe_city = city_key.lower() if city_key.lower() in CITY_PROFILES else "lucknow"
    profile = CITY_PROFILES[safe_city]
    cache_path = DATA_RAW_DIR / f"{safe_city}_forecast_14d.csv"

    if cache_path.exists() and not force_refresh:
        try:
            age_hours = (pd.Timestamp.now().timestamp() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < 6.0:
                df_cached = pd.read_csv(cache_path, parse_dates=["date"])
                if len(df_cached) >= min(horizon_days, 7):
                    return df_cached
        except Exception:
            pass

    lat = profile["latitude"]
    lon = profile["longitude"]
    days_req = max(1, min(int(horizon_days), 16))

    try:
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "forecast_days": days_req,
                "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean",
                "timezone": "Asia/Kolkata",
            },
            timeout=10,
        )
        w_resp.raise_for_status()
        w_json = w_resp.json()["daily"]
        weather_df = pd.DataFrame(
            {
                "date": pd.to_datetime(w_json["time"]),
                "temp_mean": w_json["temperature_2m_mean"],
                "temp_max": w_json["temperature_2m_max"],
                "temp_min": w_json["temperature_2m_min"],
                "rainfall_mm": w_json["precipitation_sum"],
                "humidity_pct": w_json["relative_humidity_2m_mean"],
            }
        )

        # Air quality API supports up to 5-7 forecast days; interpolate/forward-fill beyond
        aqi_daily = pd.DataFrame(columns=["date", "pm2_5", "pm10"])
        try:
            a_resp = requests.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "forecast_days": min(days_req, 7),
                    "hourly": "pm2_5,pm10",
                    "timezone": "Asia/Kolkata",
                },
                timeout=10,
            )
            a_resp.raise_for_status()
            a_json = a_resp.json()["hourly"]
            aqi_h = pd.DataFrame(
                {
                    "time": pd.to_datetime(a_json["time"]),
                    "pm2_5": a_json["pm2_5"],
                    "pm10": a_json["pm10"],
                }
            )
            aqi_h["date"] = aqi_h["time"].dt.floor("D")
            aqi_daily = aqi_h.groupby("date", as_index=False).agg(
                pm2_5=("pm2_5", "mean"), pm10=("pm10", "mean")
            )
        except Exception:
            pass

        merged = weather_df.merge(aqi_daily, on="date", how="left").sort_values("date").reset_index(drop=True)
        for col in ["temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "pm2_5", "pm10"]:
            if col in merged.columns:
                merged[col] = merged[col].interpolate(limit_direction="both")
        merged["rainfall_mm"] = merged["rainfall_mm"].clip(lower=0.0)
        if "pm2_5" in merged.columns and merged["pm2_5"].notna().any():
            merged["aqi"] = merged["pm2_5"].apply(pm25_to_indian_aqi)
        else:
            merged["aqi"] = np.nan

        merged.to_csv(cache_path, index=False)
        return merged
    except Exception:
        if cache_path.exists():
            try:
                return pd.read_csv(cache_path, parse_dates=["date"])
            except Exception:
                return None
        return None


def validate_and_ingest_aggregate_csv(
    raw_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate an uploaded hospital aggregate daily CSV (enforcing zero-PII guardrails)
    and align it with Open-Meteo weather/AQI & IDSP structure for CareFlow forecasting.
    """
    pii_tokens = {
        "patient",
        "name",
        "mrn",
        "uhid",
        "aadhaar",
        "aadhar",
        "phone",
        "mobile",
        "email",
        "address",
        "dob",
        "ssn",
        "diagnosis_note",
    }
    lower_cols = {c.lower().strip(): c for c in raw_df.columns}
    flagged = [
        orig
        for lc, orig in lower_cols.items()
        if any(tok in lc for tok in pii_tokens)
    ]
    if flagged:
        raise ValueError(
            f"Privacy guardrail rejected upload: potential PII column(s) detected ({', '.join(flagged)}). "
            "Upload aggregate daily visit counts only (e.g., date, Total, GenMed, Pediatrics, Ortho_Trauma)."
        )

    if "date" not in lower_cols:
        raise ValueError("Uploaded CSV must contain a 'date' column (YYYY-MM-DD).")

    df = raw_df.rename(columns={lower_cols["date"]: "date"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if len(df) < 35:
        raise ValueError("Uploaded CSV must contain at least 35 daily rows for lag & rolling features.")

    # Support either full ailment columns, department columns, or just Total
    has_all_ailments = all(a in df.columns for a in AILMENTS)
    has_depts = all(d in df.columns for d in DEPARTMENTS)

    if not has_all_ailments:
        if has_depts:
            # Disaggregate departments into ailment shares using reference ratios
            dept_shares = {
                "GenMed": {"Febrile_Viral": 0.44, "Respiratory_Infection": 0.33, "Gastrointestinal": 0.23},
                "Pediatrics": {"Pediatric_Fever_Viral": 0.55, "Pediatric_Respiratory": 0.45},
                "Ortho_Trauma": {"Trauma_Fracture": 1.0},
            }
            for dept, shares in dept_shares.items():
                dept_vals = pd.to_numeric(df[dept], errors="coerce").fillna(0.0).clip(lower=0.0)
                for ail, w in shares.items():
                    df[ail] = np.round(dept_vals * w).astype(int)
        elif "Total" in df.columns:
            tot_vals = pd.to_numeric(df["Total"], errors="coerce").fillna(0.0).clip(lower=0.0)
            tot_shares = {
                "Febrile_Viral": 0.28,
                "Respiratory_Infection": 0.21,
                "Gastrointestinal": 0.15,
                "Pediatric_Fever_Viral": 0.14,
                "Pediatric_Respiratory": 0.12,
                "Trauma_Fracture": 0.10,
            }
            for ail, w in tot_shares.items():
                df[ail] = np.round(tot_vals * w).astype(int)
        else:
            raise ValueError(
                "CSV must provide 'Total', all department columns (GenMed, Pediatrics, Ortho_Trauma), "
                "or all 6 ailment columns."
            )

    for a in AILMENTS:
        df[a] = pd.to_numeric(df[a], errors="coerce").fillna(0.0).clip(lower=0.0)
    for dept, ails in HIERARCHY_TREE.items():
        df[dept] = df[ails].sum(axis=1)
    df["Total"] = df[DEPARTMENTS].sum(axis=1)

    # Merge matching weather/AQI dates or fallback to climatological day-of-year means
    w_clean = weather_df.copy()
    w_clean["doy"] = w_clean["date"].dt.day_of_year
    doy_clim = w_clean.groupby("doy", as_index=False)[
        ["temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "aqi"]
    ].mean()

    df = df.merge(
        w_clean[["date", "temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "aqi"]],
        on="date",
        how="left",
    )
    df["doy"] = df["date"].dt.day_of_year
    df = df.merge(doy_clim, on="doy", how="left", suffixes=("", "_clim"))
    for col in ["temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "aqi"]:
        df[col] = df[col].fillna(df[f"{col}_clim"]).ffill().bfill()
    drop_cols = [f"{col}_clim" for col in ["temp_mean", "temp_max", "temp_min", "rainfall_mm", "humidity_pct", "aqi"]] + ["doy"]
    df = df.drop(columns=drop_cols)

    cal = _indian_calendar_signals(df["date"])
    for col in cal.columns:
        df[col] = cal[col].values

    # Ensure syndromic leading columns exist (derived smoothly if not provided in uploaded CSV)
    syn_map = {
        "S_Acute_Febrile_Syndrome": "Febrile_Viral",
        "S_ARI_ILI_Syndrome": "Respiratory_Infection",
        "S_Acute_Diarrheal_Syndrome": "Gastrointestinal",
        "S_Ped_Febrile_Syndrome": "Pediatric_Fever_Viral",
        "S_Ped_ARI_Syndrome": "Pediatric_Respiratory",
        "S_Injury_Trauma_Syndrome": "Trauma_Fracture",
    }
    for s_col, a_col in syn_map.items():
        if s_col not in df.columns:
            df[s_col] = df[a_col].rolling(3, min_periods=1).mean().round().astype(int)

    return df


def load_or_build_dataset(force_refresh: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed hospital operations dataset or build it from Open-Meteo + synthetic pipeline."""
    ops_path = DATA_PROCESSED_DIR / "hospital_daily_operations.csv"
    cohort_path = DATA_PROCESSED_DIR / "latest_ward_cohorts.csv"
    if ops_path.exists() and cohort_path.exists() and not force_refresh:
        ops_df = pd.read_csv(ops_path, parse_dates=["date"])
        cohort_df = pd.read_csv(cohort_path)
        return ops_df, cohort_df

    weather_df = fetch_open_meteo_weather_and_aqi(force_refresh=force_refresh)
    return generate_synthetic_hospital_operations(weather_df, save=True)


if __name__ == "__main__":
    ops, cohorts = load_or_build_dataset(force_refresh=True)
    print(f"Loaded {len(ops)} days from {ops['date'].min().date()} to {ops['date'].max().date()}")
    print("Mean Total OPD visits:", round(ops["Total"].mean(), 1))
    print("Mean Total Bed Occupancy %:", round(ops["util_Total_Beds"].mean(), 1))
    print("Max Total Bed Occupancy %:", round(ops["util_Total_Beds"].max(), 1))
    print("Mean Fever Isolation Occupancy %:", round(ops["util_Fever_Isolation"].mean(), 1))
