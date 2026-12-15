"""Constraint-Aware Scenario Copilot: Tool-Calling Parameter Extraction + SHAP-Grounded Reasoning."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .capacity_engine import simulate_capacity_horizon
from .config import DEPARTMENT_LABELS, DEPARTMENTS, WARD_LABELS, WARDS
from .optimizer import solve_capacity_milp

WEEKDAY_NAMES = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}


def parse_what_if_constraints(
    query: str,
    forecast_days: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Extract structured forecasting & MILP solver parameters from a natural-language
    hospital operations query (e.g. "What if 2 GenMed doctors take leave on Friday and AQI crosses 350?").
    """
    q = query.lower()
    doctor_delta: Dict[str, int] = {}
    bed_delta: Dict[str, float] = {}
    aqi_override: Optional[float] = None
    rainfall_override: Optional[float] = None
    temp_override: Optional[float] = None
    syndromic_multiplier: float = 1.0
    budget_limit_inr: Optional[float] = None
    target_day_index: Any = "all"

    # 1. Target day resolution (tomorrow, Day N, weekday name, next 3 days)
    if "tomorrow" in q:
        target_day_index = 1
    elif m_day := re.search(r"\bday\s+(\d{1,2})\b", q):
        d_num = int(m_day.group(1))
        if 1 <= d_num <= len(forecast_days):
            target_day_index = d_num
    elif m_next := re.search(r"\bnext\s+(\d{1,2})\s+days?\b", q):
        n_d = min(int(m_next.group(1)), len(forecast_days))
        target_day_index = list(range(1, n_d + 1))
    else:
        matched_days: List[int] = []
        for wname, w_idx in WEEKDAY_NAMES.items():
            if re.search(rf"\b{wname}\b", q):
                for fc_day in forecast_days:
                    dt_wd = pd.Timestamp(fc_day["date"]).day_of_week
                    if dt_wd == w_idx:
                        matched_days.append(int(fc_day["horizon_day"]))
        if matched_days:
            target_day_index = matched_days

    # 2. Doctor availability deltas (leave/absent vs add/extra)
    dept_patterns = {
        "GenMed": r"(?:general\s+medicine|genmed|gen\s*med|medicine)",
        "Pediatrics": r"(?:pediatrics?|paediatrics?|peds?)",
        "Ortho_Trauma": r"(?:ortho(?:pedics?)?|trauma)",
    }

    # Look for explicit "<num> <dept> doctors take leave / absent / unavailable" or "<dept> ... -<num> doctors"
    for dept, d_pat in dept_patterns.items():
        # Leave / absent / shortage / sick / off
        m_leave = re.search(
            rf"(\d+)\s+(?:\w+\s+){{0,2}}{d_pat}(?:\s+\w+){{0,3}}\s+(?:doctor|doctors|docs|physician|physicians)\s+(?:take\s+leave|on\s+leave|leave|absent|sick|off|unavailable)",
            q,
        ) or re.search(
            rf"(\d+)\s+{d_pat}\s+(?:doctor|doctors|docs)",
            q,
        )
        if m_leave:
            cnt = int(m_leave.group(1))
            if any(w in q for w in ("add", "extra", "hire", "join", "plus")):
                doctor_delta[dept] = cnt
            else:
                doctor_delta[dept] = -cnt

    # Generic doctor leave if no specific dept matched
    if not doctor_delta:
        m_gen_doc = re.search(r"(\d+)\s+doctors?\s+(?:take\s+leave|on\s+leave|absent|unavailable|off)", q)
        if m_gen_doc:
            doctor_delta["GenMed"] = -int(m_gen_doc.group(1))

    # 3. Bed closures / maintenance / extra beds
    ward_patterns = {
        "General_Ward": r"(?:general\s+ward|general\s+beds?|gen\s+beds?)",
        "Fever_Isolation": r"(?:fever\s+(?:isolation\s+)?ward|isolation\s+beds?|fever\s+beds?)",
        "Pediatrics_Ward": r"(?:pediatric\s+ward|pediatrics\s+beds?|ped\s+beds?)",
        "ICU_HDU": r"(?:icu|hdu|intensive\s+care)",
    }
    for ward, w_pat in ward_patterns.items():
        m_bed = re.search(rf"(\d+)\s+{w_pat}", q)
        if m_bed:
            cnt = float(m_bed.group(1))
            if any(w in q for w in ("close", "closed", "maintenance", "outage", "unavailable", "reduce", "minus", "down")):
                bed_delta[ward] = -cnt
            elif any(w in q for w in ("add", "open", "extra", "increase")):
                bed_delta[ward] = cnt

    # 4. Exogenous overrides: AQI, Rainfall, Temperature
    m_aqi = re.search(r"aqi\s*(?:crosses|hits|reaches|is|at|=|>|>=|to|of)?\s*(\d{2,3})", q)
    if m_aqi:
        aqi_override = float(m_aqi.group(1))
    elif "smog" in q or "severe pollution" in q:
        aqi_override = 380.0

    m_rain = re.search(r"(?:rainfall|rain)\s*(?:crosses|hits|reaches|is|at|=|>|to|of)?\s*(\d{1,3})\s*(?:mm)?", q)
    if m_rain:
        rainfall_override = float(m_rain.group(1))
    elif "heavy monsoon" in q or "cloudburst" in q:
        rainfall_override = 85.0

    m_temp = re.search(r"(?:temp|temperature)\s*(?:crosses|hits|reaches|drops\s+to|is|at|=)?\s*(\d{1,2})\s*(?:c|°c)?", q)
    if m_temp:
        temp_override = float(m_temp.group(1))

    # 5. Syndromic outbreak shock (e.g. "fever spikes 40%" or "syndromic surge 30%")
    m_syn = re.search(r"(?:spike|surge|outbreak|increase|jump)\s*(?:by|of)?\s*(\d{1,3})\s*%", q)
    if m_syn:
        syndromic_multiplier = 1.0 + float(m_syn.group(1)) / 100.0
    elif any(w in q for w in ("dengue outbreak", "flu outbreak", "viral surge", "epidemic")):
        syndromic_multiplier = 1.35

    # 6. Budget limit
    m_budget = re.search(r"(?:budget|cap|under)\s*(?:rs\.?|inr|₹)?\s*(\d{3,6})", q)
    if m_budget:
        budget_limit_inr = float(m_budget.group(1))

    return {
        "doctor_delta": doctor_delta,
        "bed_delta": bed_delta,
        "aqi_override": aqi_override,
        "rainfall_override": rainfall_override,
        "temp_override": temp_override,
        "syndromic_multiplier": round(syndromic_multiplier, 2),
        "budget_limit_inr": budget_limit_inr,
        "target_day_index": target_day_index,
    }


def _optional_llm_extract(query: str, forecast_days: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    If OPENAI_API_KEY is configured, attempt structured JSON tool-calling extraction;
    falls back cleanly to deterministic clinical NLP parser otherwise.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        import httpx

        schema_hint = {
            "doctor_delta": "dict of {GenMed|Pediatrics|Ortho_Trauma: int}",
            "bed_delta": "dict of {General_Ward|Fever_Isolation|Pediatrics_Ward|ICU_HDU: number}",
            "aqi_override": "float or null",
            "rainfall_override": "float or null",
            "temp_override": "float or null",
            "syndromic_multiplier": "float (default 1.0)",
            "budget_limit_inr": "float or null",
            "target_day_index": "int, list[int], or 'all'",
        }
        dates_ctx = [{"horizon_day": d["horizon_day"], "date": d["date"], "day_name": d["day_name"]} for d in forecast_days]
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "gpt-4o-mini",
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Extract CareFlow operational constraint parameters as JSON matching: "
                            f"{json.dumps(schema_hint)}. Horizon dates: {json.dumps(dates_ctx)}."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
            },
            timeout=6.0,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return {
                "doctor_delta": parsed.get("doctor_delta") or {},
                "bed_delta": parsed.get("bed_delta") or {},
                "aqi_override": parsed.get("aqi_override"),
                "rainfall_override": parsed.get("rainfall_override"),
                "temp_override": parsed.get("temp_override"),
                "syndromic_multiplier": float(parsed.get("syndromic_multiplier") or 1.0),
                "budget_limit_inr": parsed.get("budget_limit_inr"),
                "target_day_index": parsed.get("target_day_index", "all"),
            }
    except Exception:
        return None
    return None


def run_scenario_copilot(
    query: str,
    ops_df: pd.DataFrame,
    cohorts_df: pd.DataFrame,
    forecaster: Any,
    horizon_days: int = 7,
    quantile_key: str = "q90",
    live_forecast_weather: Optional[pd.DataFrame] = None,
    capacity_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute a full Constraint-Aware Scenario Copilot cycle:
    1. Parse natural-language constraints into structured ML + OR-Tools parameters
    2. Re-run Hierarchical LightGBM Quantile Forecasting with exogenous overrides
    3. Re-run Erlang-C + Two-Stage LOS Capacity Simulation (unmitigated stress)
    4. Run OR-Tools CBC MILP Optimizer to compute optimal mitigation plan
    5. Generate SHAP-grounded root-cause & mathematical impact explanation
    """
    base_fc = forecaster.forecast_horizon(
        ops_df, horizon_days=horizon_days, live_forecast_weather=live_forecast_weather
    )
    params = _optional_llm_extract(query, base_fc["days"])
    extraction_mode = "LLM Tool-Calling" if params is not None else "Deterministic Constraint Parser"
    if params is None:
        params = parse_what_if_constraints(query, base_fc["days"])

    has_exog_override = any(
        [
            params["aqi_override"] is not None,
            params["rainfall_override"] is not None,
            params["temp_override"] is not None,
            abs(params["syndromic_multiplier"] - 1.0) > 1e-3,
        ]
    )

    if has_exog_override:
        scen_fc = forecaster.forecast_horizon(
            ops_df,
            horizon_days=horizon_days,
            scenario_overrides=params,
            live_forecast_weather=live_forecast_weather,
        )
    else:
        scen_fc = base_fc

    staff_ov = {
        "doctor_delta": params["doctor_delta"],
        "bed_delta": params["bed_delta"],
        "target_day_index": params["target_day_index"],
    }

    cap_unmitigated = simulate_capacity_horizon(
        scen_fc["days"],
        cohorts_df,
        quantile_key=quantile_key,
        staff_overrides=staff_ov,
        capacity_config=capacity_config,
    )
    milp_result = solve_capacity_milp(
        scen_fc["days"],
        cap_unmitigated,
        staff_overrides=staff_ov,
        budget_limit_inr=params["budget_limit_inr"],
        capacity_config=capacity_config,
    )
    cap_mitigated = simulate_capacity_horizon(
        scen_fc["days"],
        cohorts_df,
        quantile_key=quantile_key,
        staff_overrides=staff_ov,
        plan_actions=milp_result["daily_plan"],
        capacity_config=capacity_config,
    )

    # Identify peak stress day for SHAP root-cause grounding
    peak_day_idx = max(
        range(len(cap_unmitigated["days"])),
        key=lambda i: (
            cap_unmitigated["days"][i]["summary"]["peak_dept_wait_minutes"]
            + 5.0 * cap_unmitigated["days"][i]["summary"]["total_bed_shortage"]
        ),
    )
    peak_fc_day = scen_fc["days"][peak_day_idx]
    peak_cap_before = cap_unmitigated["days"][peak_day_idx]
    peak_cap_after = cap_mitigated["days"][peak_day_idx]
    shap_groups = peak_fc_day["shap_drivers_total"]["driver_groups"]

    # Build grounded explanation referencing exact SHAP percentages & Erlang-C / MILP numbers
    driver_phrases = [
        f"{g['driver']} ({g['share_pct']}%, {'+' if g['shap_visits'] >= 0 else ''}{g['shap_visits']} visits)"
        for g in shap_groups[:3]
    ]
    kpis_b = cap_unmitigated["kpis"]
    kpis_a = cap_mitigated["kpis"]

    cards = milp_result["action_cards"]
    top_actions_txt = "; ".join(c["title"] for c in cards[:3]) if cards else "No capacity interventions required; baseline staffing absorbs demand."

    explanation = (
        f"Scenario analyzed across {horizon_days} days ({quantile_key.upper()} surge bound). "
        f"Peak pressure lands on {peak_fc_day['date']} ({peak_fc_day['day_name']}), with projected total demand of "
        f"{peak_fc_day['series']['Total'][quantile_key]} visits. "
        f"LightGBM TreeSHAP attribution for this forecast is driven by: {', '.join(driver_phrases)}. "
        f"Without intervention, peak OPD wait hits {kpis_b['peak_opd_wait_minutes']} min and total bed utilization peaks at "
        f"{kpis_b['peak_bed_utilization_pct']}% ({kpis_b['total_unmet_bed_days']} unmet bed-days). "
        f"OR-Tools CBC MILP optimal mitigation ({len(cards)} actions, est. ₹{milp_result['total_estimated_cost_inr']:,}): "
        f"{top_actions_txt}. "
        f"Approving this plan reduces peak OPD wait to {kpis_a['peak_opd_wait_minutes']} min and cuts unmet bed-days to {kpis_a['total_unmet_bed_days']}."
    )

    return {
        "query": query,
        "extraction_mode": extraction_mode,
        "parsed_constraints": params,
        "explanation": explanation,
        "peak_day": {
            "date": peak_fc_day["date"],
            "day_name": peak_fc_day["day_name"],
            "total_demand": peak_fc_day["series"]["Total"][quantile_key],
            "wait_before_min": peak_cap_before["summary"]["peak_dept_wait_minutes"],
            "wait_after_min": peak_cap_after["summary"]["peak_dept_wait_minutes"],
            "shap_drivers": shap_groups,
        },
        "forecast": scen_fc,
        "capacity_before": cap_unmitigated,
        "capacity_after": cap_mitigated,
        "milp_plan": milp_result,
    }
