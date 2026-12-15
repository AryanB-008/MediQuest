"""FastAPI Backend for CareFlow: Hospital Demand & Prescriptive Capacity Intelligence."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .capacity_engine import simulate_capacity_horizon
from .config import (
    AILMENT_PROFILES,
    AILMENTS,
    CITY_PROFILES,
    DEPARTMENT_LABELS,
    DEPARTMENTS,
    HIERARCHY_TREE,
    HOSPITAL_LOCATION,
    MAX_FORECAST_HORIZON,
    OPD_CAPACITY,
    TOTAL_FLOAT_NURSES_PER_DAY,
    WARD_BEDS,
    WARD_LABELS,
    WARDS,
)
from .copilot import run_scenario_copilot
from .data_pipeline import (
    fetch_open_meteo_future_forecast,
    fetch_open_meteo_weather_and_aqi,
    load_or_build_dataset,
    validate_and_ingest_aggregate_csv,
)
from .forecasting import CareFlowForecaster, MODEL_DIR
from .optimizer import (
    merge_approved_cards_into_plan,
    run_30_day_surge_backtest,
    solve_capacity_milp,
)

BACKTEST_CACHE_PATH = MODEL_DIR / "backtest_30d.json"

STATE: Dict[str, Any] = {}


def _default_capacity_config() -> Dict[str, Any]:
    return {
        "doctors": {d: OPD_CAPACITY[d].baseline_doctors for d in DEPARTMENTS},
        "ward_beds": {w: WARD_BEDS[w] for w in WARDS},
        "float_nurses_pool": TOTAL_FLOAT_NURSES_PER_DAY,
    }


def _estimate_cohorts_from_ops(ops_df: pd.DataFrame) -> pd.DataFrame:
    """Estimate initial remaining-LOS ward cohorts from recent daily arrivals of an uploaded CSV."""
    max_los = 10
    ward_cohorts: Dict[str, np.ndarray] = {w: np.zeros(max_los, dtype=float) for w in WARDS}
    recent = ops_df.tail(10)
    for _, row in recent.iterrows():
        for ailment in AILMENTS:
            prof = AILMENT_PROFILES[ailment]
            admits = float(row[ailment]) * prof.p_admit
            icu_adm = admits * prof.icu_escalation_share
            prim_adm = admits - icu_adm
            los_p = np.array(prof.los_distribution, dtype=float)
            los_p /= los_p.sum()
            # Steady-state expected remaining LOS profile
            for d_idx in range(max_los):
                surv = float(los_p[d_idx:].sum())
                ward_cohorts[prof.primary_ward][d_idx] += prim_adm * surv / max_los * 1.4
                ward_cohorts["ICU_HDU"][d_idx] += icu_adm * surv / max_los * 1.4
    df_c = pd.DataFrame({w: np.round(ward_cohorts[w], 2) for w in WARDS})
    df_c.insert(0, "remaining_los_days", list(range(1, max_los + 1)))
    return df_c


@asynccontextmanager
async def lifespan(app: FastAPI):
    ops_df, cohorts_df = load_or_build_dataset(force_refresh=False)
    weather_df = fetch_open_meteo_weather_and_aqi(force_refresh=False)
    live_weather_df = fetch_open_meteo_future_forecast(horizon_days=MAX_FORECAST_HORIZON)
    forecaster = CareFlowForecaster.load_or_train(ops_df, force_retrain=False)

    if BACKTEST_CACHE_PATH.exists():
        with open(BACKTEST_CACHE_PATH, "r") as f:
            backtest_report = json.load(f)
    else:
        backtest_report = run_30_day_surge_backtest(ops_df, forecaster)
        BACKTEST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BACKTEST_CACHE_PATH, "w") as f:
            json.dump(backtest_report, f, indent=2)

    STATE["default_ops_df"] = ops_df
    STATE["default_cohorts_df"] = cohorts_df
    STATE["ops_df"] = ops_df
    STATE["cohorts_df"] = cohorts_df
    STATE["weather_df"] = weather_df
    STATE["live_weather_df"] = live_weather_df
    STATE["forecaster"] = forecaster
    STATE["backtest_report"] = backtest_report
    STATE["capacity_config"] = _default_capacity_config()
    STATE["city_key"] = "lucknow"
    STATE["dataset_mode"] = "Reference District Hospital Profile (Lucknow)"
    yield


app = FastAPI(
    title="CareFlow Prescriptive Hospital Intelligence API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlanSimulationRequest(BaseModel):
    horizon_days: int = Field(default=14, ge=1, le=MAX_FORECAST_HORIZON)
    quantile: str = Field(default="q90", pattern="^(q50|q80|q90)$")
    approved_card_ids: List[str] = Field(default_factory=list)
    budget_limit_inr: Optional[float] = None


class CopilotQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=600)
    horizon_days: int = Field(default=7, ge=1, le=MAX_FORECAST_HORIZON)
    quantile: str = Field(default="q90", pattern="^(q50|q80|q90)$")


class CapacityConfigRequest(BaseModel):
    doctors: Dict[str, int]
    ward_beds: Dict[str, int]
    float_nurses_pool: int = Field(default=TOTAL_FLOAT_NURSES_PER_DAY, ge=0, le=30)


class CsvUploadRequest(BaseModel):
    csv_text: str = Field(..., min_length=20)
    dataset_label: Optional[str] = None


class CityProfileRequest(BaseModel):
    city_key: str = Field(..., pattern="^(lucknow|delhi|mumbai|bengaluru)$")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    ops_df = STATE["ops_df"]
    city_key = STATE.get("city_key", "lucknow")
    return {
        "status": "ok",
        "hospital": CITY_PROFILES.get(city_key, HOSPITAL_LOCATION),
        "city_key": city_key,
        "dataset_mode": STATE["dataset_mode"],
        "dataset_days": len(ops_df),
        "date_range": {
            "start": str(ops_df["date"].min().date()),
            "end": str(ops_df["date"].max().date()),
        },
        "live_weather_feed_active": STATE.get("live_weather_df") is not None,
        "models_loaded": True,
    }


@app.get("/api/overview")
def get_overview(
    horizon: int = Query(default=14, ge=1, le=MAX_FORECAST_HORIZON),
    quantile: str = Query(default="q90", pattern="^(q50|q80|q90)$"),
) -> Dict[str, Any]:
    ops_df = STATE["ops_df"]
    cohorts_df = STATE["cohorts_df"]
    forecaster: CareFlowForecaster = STATE["forecaster"]
    cap_cfg: Dict[str, Any] = STATE["capacity_config"]
    live_weather_df = STATE.get("live_weather_df")

    forecast = forecaster.forecast_horizon(
        ops_df, horizon_days=horizon, live_forecast_weather=live_weather_df
    )
    cap_baseline = simulate_capacity_horizon(
        forecast["days"], cohorts_df, quantile_key=quantile, capacity_config=cap_cfg
    )
    milp_plan = solve_capacity_milp(
        forecast["days"], cap_baseline, capacity_config=cap_cfg
    )
    cap_mitigated = simulate_capacity_horizon(
        forecast["days"],
        cohorts_df,
        quantile_key=quantile,
        plan_actions=milp_plan["daily_plan"],
        capacity_config=cap_cfg,
    )

    tail = ops_df.tail(30).copy()
    historical_tail = []
    for _, row in tail.iterrows():
        historical_tail.append(
            {
                "date": str(row["date"].date()),
                "Total": int(row["Total"]),
                "GenMed": int(row["GenMed"]),
                "Pediatrics": int(row["Pediatrics"]),
                "Ortho_Trauma": int(row["Ortho_Trauma"]),
                "Febrile_Viral": int(row["Febrile_Viral"]),
                "Respiratory_Infection": int(row["Respiratory_Infection"]),
                "Gastrointestinal": int(row["Gastrointestinal"]),
                "Pediatric_Fever_Viral": int(row["Pediatric_Fever_Viral"]),
                "Pediatric_Respiratory": int(row["Pediatric_Respiratory"]),
                "Trauma_Fracture": int(row["Trauma_Fracture"]),
                "aqi": round(float(row["aqi"]), 1),
                "rainfall_mm": round(float(row["rainfall_mm"]), 1),
                "temp_mean": round(float(row["temp_mean"]), 1),
                "util_Total_Beds": round(float(row.get("util_Total_Beds", 60.0)), 1),
                "S_Acute_Febrile_Syndrome": int(row["S_Acute_Febrile_Syndrome"]),
                "S_ARI_ILI_Syndrome": int(row["S_ARI_ILI_Syndrome"]),
            }
        )

    city_key = STATE.get("city_key", "lucknow")
    metadata = {
        "hospital": CITY_PROFILES.get(city_key, HOSPITAL_LOCATION),
        "city_key": city_key,
        "available_cities": {
            k: f"{v['city']}, {v['state']}" for k, v in CITY_PROFILES.items()
        },
        "dataset_mode": STATE["dataset_mode"],
        "capacity_config": cap_cfg,
        "departments": {d: DEPARTMENT_LABELS[d] for d in DEPARTMENTS},
        "hierarchy_tree": HIERARCHY_TREE,
        "wards": {
            w: {"label": WARD_LABELS[w], "beds": int(cap_cfg["ward_beds"].get(w, WARD_BEDS[w]))}
            for w in WARDS
        },
        "opd_capacity": {
            d: {
                "baseline_doctors": int(cap_cfg["doctors"].get(d, OPD_CAPACITY[d].baseline_doctors)),
                "mean_consult_minutes": OPD_CAPACITY[d].mean_consult_minutes,
                "target_wait_minutes": OPD_CAPACITY[d].target_wait_minutes,
                "slots_per_extra_session": OPD_CAPACITY[d].slots_per_extra_session,
            }
            for d in DEPARTMENTS
        },
        "ailment_profiles": {
            a: {
                "label": AILMENT_PROFILES[a].label,
                "department": AILMENT_PROFILES[a].department,
                "idsp_syndrome": AILMENT_PROFILES[a].idsp_syndrome_label,
                "p_admit": AILMENT_PROFILES[a].p_admit,
                "mean_los_days": AILMENT_PROFILES[a].mean_los_days,
                "primary_ward": AILMENT_PROFILES[a].primary_ward,
            }
            for a in AILMENTS
        },
    }

    return {
        "metadata": metadata,
        "historical_tail": historical_tail,
        "forecast": forecast,
        "capacity_baseline": cap_baseline,
        "milp_plan": milp_plan,
        "capacity_mitigated": cap_mitigated,
    }


@app.post("/api/config/capacity")
def update_capacity_config(req: CapacityConfigRequest) -> Dict[str, Any]:
    docs = {
        d: max(1, min(25, int(req.doctors.get(d, OPD_CAPACITY[d].baseline_doctors))))
        for d in DEPARTMENTS
    }
    beds = {
        w: max(8, min(500, int(req.ward_beds.get(w, WARD_BEDS[w]))))
        for w in WARDS
    }
    STATE["capacity_config"] = {
        "doctors": docs,
        "ward_beds": beds,
        "float_nurses_pool": int(req.float_nurses_pool),
    }
    return {"status": "updated", "capacity_config": STATE["capacity_config"]}


@app.post("/api/config/city")
def update_city_profile(req: CityProfileRequest) -> Dict[str, Any]:
    ck = req.city_key.lower()
    live_w = fetch_open_meteo_future_forecast(horizon_days=MAX_FORECAST_HORIZON, city_key=ck)
    STATE["city_key"] = ck
    STATE["live_weather_df"] = live_w
    prof = CITY_PROFILES[ck]
    if "Reference" in str(STATE.get("dataset_mode", "")):
        STATE["dataset_mode"] = f"Reference Hospital Profile ({prof['city']}, {prof['state']})"
    return {
        "status": "updated",
        "city_key": ck,
        "hospital": prof,
        "live_weather_feed_active": live_w is not None,
    }


@app.post("/api/data/upload-csv")
def upload_aggregate_csv(req: CsvUploadRequest) -> Dict[str, Any]:
    try:
        raw_df = pd.read_csv(io.StringIO(req.csv_text))
        ingested = validate_and_ingest_aggregate_csv(raw_df, STATE["weather_df"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}")

    STATE["ops_df"] = ingested
    STATE["cohorts_df"] = _estimate_cohorts_from_ops(ingested)
    STATE["dataset_mode"] = req.dataset_label or "Uploaded Custom Aggregate CSV"
    return {
        "status": "ingested",
        "dataset_mode": STATE["dataset_mode"],
        "rows": len(ingested),
        "date_range": {
            "start": str(ingested["date"].min().date()),
            "end": str(ingested["date"].max().date()),
        },
    }


@app.post("/api/data/reset")
def reset_to_reference_data() -> Dict[str, Any]:
    STATE["ops_df"] = STATE["default_ops_df"]
    STATE["cohorts_df"] = STATE["default_cohorts_df"]
    STATE["capacity_config"] = _default_capacity_config()
    STATE["city_key"] = "lucknow"
    STATE["live_weather_df"] = fetch_open_meteo_future_forecast(horizon_days=MAX_FORECAST_HORIZON, city_key="lucknow")
    STATE["dataset_mode"] = "Reference District Hospital Profile (Lucknow)"
    return {"status": "reset", "dataset_mode": STATE["dataset_mode"]}


@app.get("/api/data/sample-csv", response_class=PlainTextResponse)
def download_sample_csv() -> str:
    sample = STATE["default_ops_df"].tail(60)[["date", "Total", "GenMed", "Pediatrics", "Ortho_Trauma"]].copy()
    sample["date"] = sample["date"].dt.strftime("%Y-%m-%d")
    return sample.to_csv(index=False)


@app.post("/api/plan/simulate")
def simulate_approved_plan(req: PlanSimulationRequest) -> Dict[str, Any]:
    ops_df = STATE["ops_df"]
    cohorts_df = STATE["cohorts_df"]
    forecaster: CareFlowForecaster = STATE["forecaster"]
    cap_cfg: Dict[str, Any] = STATE["capacity_config"]

    forecast = forecaster.forecast_horizon(
        ops_df, horizon_days=req.horizon_days, live_forecast_weather=STATE.get("live_weather_df")
    )
    cap_baseline = simulate_capacity_horizon(
        forecast["days"], cohorts_df, quantile_key=req.quantile, capacity_config=cap_cfg
    )
    milp_plan = solve_capacity_milp(
        forecast["days"], cap_baseline, budget_limit_inr=req.budget_limit_inr, capacity_config=cap_cfg
    )

    approved_actions = merge_approved_cards_into_plan(milp_plan["action_cards"], req.approved_card_ids)
    cap_approved = simulate_capacity_horizon(
        forecast["days"],
        cohorts_df,
        quantile_key=req.quantile,
        plan_actions=approved_actions,
        capacity_config=cap_cfg,
    )
    approved_cost = sum(
        c["cost_inr"] for c in milp_plan["action_cards"] if c["card_id"] in set(req.approved_card_ids)
    )
    return {
        "approved_count": len(req.approved_card_ids),
        "approved_cost_inr": int(approved_cost),
        "capacity_approved": cap_approved,
    }


@app.post("/api/copilot/query")
def copilot_query(req: CopilotQueryRequest) -> Dict[str, Any]:
    ops_df = STATE["ops_df"]
    cohorts_df = STATE["cohorts_df"]
    forecaster: CareFlowForecaster = STATE["forecaster"]
    return run_scenario_copilot(
        query=req.query,
        ops_df=ops_df,
        cohorts_df=cohorts_df,
        forecaster=forecaster,
        horizon_days=req.horizon_days,
        quantile_key=req.quantile,
        live_forecast_weather=STATE.get("live_weather_df"),
        capacity_config=STATE["capacity_config"],
    )


@app.get("/api/evaluation")
def get_evaluation() -> Dict[str, Any]:
    forecaster: CareFlowForecaster = STATE["forecaster"]
    return {
        "forecasting_evaluation": forecaster.evaluation_report,
        "surge_backtest_30d": STATE["backtest_report"],
        "data_provenance": [
            {
                "source": "Open-Meteo Historical & Live 14d Forecast Weather/AQI API",
                "license": "CC BY 4.0",
                "role": "Real daily Lucknow temperature, rainfall, humidity, PM2.5 -> CPCB AQI (2023-2026 + 14d forecast)",
                "contains_pii": False,
            },
            {
                "source": "NCDC India IDSP Weekly Outbreak Reports (Week 25, 2026)",
                "license": "Government Publication",
                "role": "Empirical disease taxonomy validation (Gastroenteritis/ADD, Dengue/Febrile, ARI clusters) & 'S'/'P' reporting",
                "contains_pii": False,
            },
            {
                "source": "IDSP-Structured Synthetic Hospital Operations Layer",
                "license": "Project Synthetic (Apache-2.0)",
                "role": "Syndromic 'S' leading indicators -> Presumptive 'P' OPD arrivals & LOS ward cohorts",
                "contains_pii": False,
            },
            {
                "source": "NITI Aayog & UP CAG District Hospital Audit Baselines",
                "license": "Government Public Report",
                "role": "Calibrated 57-60% mean bed occupancy, surge thresholds (>80%), and OPD staffing ratios",
                "contains_pii": False,
            },
        ],
    }
