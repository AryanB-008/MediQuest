"""Capacity Engine: Erlang-C (M/M/c) OPD Queueing Model and Two-Stage Length-of-Stay (LOS) Bed Flow."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import (
    AILMENT_PROFILES,
    AILMENTS,
    BEDS_PER_FLOAT_NURSE,
    DEPARTMENTS,
    OPD_CAPACITY,
    WARD_BEDS,
    WARD_LABELS,
    WARDS,
)


def compute_erlang_c_metrics(
    daily_arrivals: float,
    doctors: int,
    mean_consult_minutes: float,
    peak_hour_share: float,
    shift_hours: float = 6.0,
) -> Dict[str, float]:
    """
    Compute M/M/c Erlang-C OPD waiting metrics during the peak clinic window,
    with smooth transient-overload fluid extension when utilization rho >= 0.96.
    """
    c = max(int(doctors), 1)
    lam = max(float(daily_arrivals), 0.0) * peak_hour_share  # arrivals / peak hour
    mu = 60.0 / max(mean_consult_minutes, 1.0)  # service rate / doctor / hour
    total_service_rate = c * mu
    a = lam / mu  # offered load in Erlangs
    rho = a / c

    def _erlang_c_prob(offered: float, servers: int, util: float) -> float:
        # Compute stable sum_{k=0}^{c-1} a^k / k!
        sum_terms = 0.0
        term = 1.0
        for k in range(servers):
            if k > 0:
                term *= offered / k
            sum_terms += term
        last_term = term * (offered / servers)
        top = last_term / max(1.0 - util, 1e-6)
        return top / (sum_terms + top)

    if rho < 0.96:
        prob_wait = _erlang_c_prob(a, c, rho)
        wq_hours = prob_wait / (total_service_rate - lam)
        wait_minutes = wq_hours * 60.0
        lq = prob_wait * rho / (1.0 - rho)
    else:
        # Smoothly bridge steady-state Erlang-C at rho=0.96 with finite 2-hour peak-window queue buildup
        rho_cap = 0.96
        a_cap = rho_cap * c
        prob_wait = _erlang_c_prob(a_cap, c, rho_cap)
        base_wait = (prob_wait / (total_service_rate * (1.0 - rho_cap))) * 60.0
        excess_rate = lam - (rho_cap * total_service_rate)
        # Transient M/M/c fluid queue over 120-min peak block (average wait = 0.5 * final backlog / capacity)
        transient_wait = (excess_rate / total_service_rate) * 60.0
        wait_minutes = base_wait + transient_wait
        prob_wait = min(0.999, prob_wait + 0.04 * (rho - 0.96) / 0.2)
        lq = (lam * wait_minutes) / 60.0

    # Daily total OPD slot capacity across the shift
    daily_slots = c * (shift_hours * 60.0 / mean_consult_minutes)
    slot_shortage = max(0.0, daily_arrivals - daily_slots)

    return {
        "doctors": c,
        "peak_arrivals_per_hr": round(lam, 2),
        "capacity_per_hr": round(total_service_rate, 2),
        "utilization_pct": round(100.0 * rho, 1),
        "prob_wait_pct": round(100.0 * prob_wait, 1),
        "avg_wait_minutes": round(wait_minutes, 1),
        "avg_queue_length": round(lq, 1),
        "daily_slot_capacity": round(daily_slots, 1),
        "slot_shortage": round(slot_shortage, 1),
    }


def simulate_capacity_horizon(
    forecast_days: List[Dict[str, Any]],
    initial_cohorts_df: pd.DataFrame,
    quantile_key: str = "q90",
    staff_overrides: Optional[Dict[str, Any]] = None,
    plan_actions: Optional[List[Dict[str, Any]]] = None,
    capacity_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run Erlang-C OPD queueing + Two-Stage LOS Bed-Flow model over the forecast horizon.

    Args:
        forecast_days: list of daily forecast dicts from CareFlowForecaster.forecast_horizon
        initial_cohorts_df: dataframe with columns ['remaining_los_days', *WARDS]
        quantile_key: 'q50', 'q80', or 'q90' (default 'q90' for early surge warning)
        staff_overrides: optional scenario deltas (e.g., {'doctor_delta': {'GenMed': -2}, 'bed_delta': {'General_Ward': -10}, 'target_day_index': 5})
        plan_actions: optional approved MILP action list by day (extra_sessions, float_nurses, converted_beds)
    """
    max_los = max(
        int(initial_cohorts_df["remaining_los_days"].max()),
        max((len(p.los_distribution) for p in AILMENT_PROFILES.values()), default=10),
    )
    # State vector per ward: index 1..max_los
    cohorts: Dict[str, np.ndarray] = {}
    for w in WARDS:
        vec = np.zeros(max_los + 1, dtype=float)
        for _, row in initial_cohorts_df.iterrows():
            d = int(row["remaining_los_days"])
            vec[d] = float(row[w])
        cohorts[w] = vec

    actions_by_day: Dict[int, Dict[str, Any]] = {}
    if plan_actions:
        for act in plan_actions:
            actions_by_day[int(act["horizon_day"])] = act

    daily_results: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    for day_fc in forecast_days:
        h = int(day_fc["horizon_day"])
        dt = day_fc["date"]
        series = day_fc["series"]
        day_act = actions_by_day.get(h, {})

        # Determine if staff/bed scenario overrides apply on this horizon day
        ov_applies = False
        if staff_overrides:
            td = staff_overrides.get("target_day_index")
            if td is None or td == "all" or td == h or (isinstance(td, list) and h in td):
                ov_applies = True

        # 1. OPD Erlang-C per department
        opd_dept_metrics: Dict[str, Any] = {}
        max_wait_today = 0.0
        total_slot_shortage = 0.0

        custom_docs = (capacity_config or {}).get("doctors", {})
        custom_beds = (capacity_config or {}).get("ward_beds", {})

        for dept in DEPARTMENTS:
            cfg = OPD_CAPACITY[dept]
            demand_d = float(series[dept][quantile_key])
            doc_delta = 0
            if ov_applies and staff_overrides:
                doc_delta = int(staff_overrides.get("doctor_delta", {}).get(dept, 0))
            extra_sessions = int(day_act.get("extra_sessions", {}).get(dept, 0))
            # Sunday usually has ~1 fewer routine OPD doctor unless covered by extra session
            is_sun = day_fc["day_name"] == "Sun"
            cfg_docs = int(custom_docs.get(dept, cfg.baseline_doctors))
            base_docs = max(1, cfg_docs - (1 if (is_sun and cfg_docs >= 3) else 0))
            effective_docs = max(1, base_docs + doc_delta + extra_sessions)

            ec = compute_erlang_c_metrics(
                daily_arrivals=demand_d,
                doctors=effective_docs,
                mean_consult_minutes=cfg.mean_consult_minutes,
                peak_hour_share=cfg.peak_hour_share,
                shift_hours=cfg.shift_hours,
            )
            ec["department"] = dept
            ec["baseline_doctors"] = base_docs
            ec["extra_sessions_added"] = extra_sessions
            ec["forecast_arrivals"] = round(demand_d, 1)
            ec["status"] = (
                "CRITICAL"
                if ec["avg_wait_minutes"] > cfg.target_wait_minutes * 1.6 or ec["utilization_pct"] >= 96
                else "WATCH"
                if ec["avg_wait_minutes"] > cfg.target_wait_minutes
                else "NORMAL"
            )
            opd_dept_metrics[dept] = ec
            max_wait_today = max(max_wait_today, ec["avg_wait_minutes"])
            total_slot_shortage += ec["slot_shortage"]

            if ec["status"] in ("WATCH", "CRITICAL"):
                warnings.append(
                    {
                        "horizon_day": h,
                        "date": dt,
                        "type": "OPD_QUEUE",
                        "resource": dept,
                        "severity": ec["status"],
                        "metric": f"{ec['avg_wait_minutes']} min avg wait ({ec['utilization_pct']}% peak util)",
                    }
                )

        # 2. Two-Stage LOS Bed-Flow simulation per ward
        # Step A: Advance existing cohorts by 1 day -> expected discharges
        ward_start_occ: Dict[str, float] = {}
        ward_discharges: Dict[str, float] = {}
        for w in WARDS:
            ward_start_occ[w] = float(cohorts[w][1:].sum())
            disch = float(cohorts[w][1])
            ward_discharges[w] = disch
            cohorts[w][1:max_los] = cohorts[w][2 : max_los + 1]
            cohorts[w][max_los] = 0.0

        # Step B: Compute new admissions from forecasted ailment arrivals * P(Admit | ailment)
        ward_new_admits: Dict[str, float] = {w: 0.0 for w in WARDS}
        ailment_admits: Dict[str, float] = {}
        for ailment in AILMENTS:
            prof = AILMENT_PROFILES[ailment]
            arr_a = float(series[ailment][quantile_key])
            admits_a = arr_a * prof.p_admit
            ailment_admits[ailment] = round(admits_a, 2)

            icu_adm = admits_a * prof.icu_escalation_share
            prim_adm = admits_a - icu_adm
            ward_new_admits[prof.primary_ward] += prim_adm
            ward_new_admits["ICU_HDU"] += icu_adm

            los_probs = np.array(prof.los_distribution, dtype=float)
            los_probs /= los_probs.sum()
            for d_idx, p_los in enumerate(los_probs, start=1):
                cohorts[prof.primary_ward][d_idx] += prim_adm * p_los
                cohorts["ICU_HDU"][d_idx] += icu_adm * p_los

        # Step C: Effective bed capacities (with scenario deltas + MILP conversions + float nurses)
        conv_to_fever = int(day_act.get("convert_gen_to_fever", 0))
        conv_to_ped = int(day_act.get("convert_gen_to_ped", 0))
        float_nurses = day_act.get("float_nurses", {})

        ward_metrics: Dict[str, Any] = {}
        total_bed_shortage = 0.0
        total_occ = 0.0
        total_cap = 0.0

        for w in WARDS:
            base_cap = float(custom_beds.get(w, WARD_BEDS[w]))
            bed_delta = 0.0
            if ov_applies and staff_overrides:
                bed_delta = float(staff_overrides.get("bed_delta", {}).get(w, 0.0))

            conv_delta = 0.0
            if w == "General_Ward":
                conv_delta = -(conv_to_fever + conv_to_ped)
            elif w == "Fever_Isolation":
                conv_delta = float(conv_to_fever)
            elif w == "Pediatrics_Ward":
                conv_delta = float(conv_to_ped)

            nurses_w = int(float_nurses.get(w, 0))
            nurse_surge_beds = nurses_w * BEDS_PER_FLOAT_NURSE

            eff_cap = max(4.0, base_cap + bed_delta + conv_delta + nurse_surge_beds)
            proj_demand = ward_start_occ[w] - ward_discharges[w] + ward_new_admits[w]
            util_pct = 100.0 * proj_demand / eff_cap
            shortage = max(0.0, proj_demand - eff_cap)

            status = (
                "CRITICAL"
                if util_pct >= 98.0 or shortage > 0.5
                else "WATCH"
                if util_pct >= 82.0
                else "NORMAL"
            )
            ward_metrics[w] = {
                "ward": w,
                "label": WARD_LABELS[w],
                "base_beds": int(base_cap),
                "effective_beds": round(eff_cap, 1),
                "start_occupied": round(ward_start_occ[w], 1),
                "expected_discharges": round(ward_discharges[w], 1),
                "new_admissions": round(ward_new_admits[w], 1),
                "projected_bed_demand": round(proj_demand, 1),
                "utilization_pct": round(util_pct, 1),
                "bed_shortage": round(shortage, 1),
                "converted_delta": round(conv_delta, 1),
                "float_nurses_assigned": nurses_w,
                "status": status,
            }
            total_bed_shortage += shortage
            total_occ += proj_demand
            total_cap += eff_cap

            if status in ("WATCH", "CRITICAL"):
                warnings.append(
                    {
                        "horizon_day": h,
                        "date": dt,
                        "type": "INPATIENT_BED",
                        "resource": w,
                        "severity": status,
                        "metric": f"{round(proj_demand, 1)}/{round(eff_cap, 0)} beds ({round(util_pct, 1)}% util)",
                    }
                )

        daily_results.append(
            {
                "horizon_day": h,
                "date": dt,
                "day_name": day_fc["day_name"],
                "opd": opd_dept_metrics,
                "wards": ward_metrics,
                "ailment_admissions": ailment_admits,
                "summary": {
                    "total_opd_demand": round(float(series["Total"][quantile_key]), 1),
                    "peak_dept_wait_minutes": round(max_wait_today, 1),
                    "total_opd_slot_shortage": round(total_slot_shortage, 1),
                    "total_bed_demand": round(total_occ, 1),
                    "total_effective_beds": round(total_cap, 1),
                    "total_bed_utilization_pct": round(100.0 * total_occ / max(total_cap, 1.0), 1),
                    "total_bed_shortage": round(total_bed_shortage, 1),
                },
            }
        )

    peak_wait = max((d["summary"]["peak_dept_wait_minutes"] for d in daily_results), default=0.0)
    peak_bed_util = max((d["summary"]["total_bed_utilization_pct"] for d in daily_results), default=0.0)
    total_unmet_bed_days = sum(d["summary"]["total_bed_shortage"] for d in daily_results)
    total_unmet_opd_slots = sum(d["summary"]["total_opd_slot_shortage"] for d in daily_results)
    critical_warnings = sum(1 for w in warnings if w["severity"] == "CRITICAL")

    return {
        "quantile_used": quantile_key,
        "days": daily_results,
        "warnings": warnings,
        "kpis": {
            "peak_opd_wait_minutes": round(peak_wait, 1),
            "peak_bed_utilization_pct": round(peak_bed_util, 1),
            "total_unmet_bed_days": round(total_unmet_bed_days, 1),
            "total_unmet_opd_slots": round(total_unmet_opd_slots, 1),
            "critical_alert_count": critical_warnings,
            "total_warning_count": len(warnings),
        },
    }
