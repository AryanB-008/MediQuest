"""Prescriptive MILP Optimization Engine (Google OR-Tools) and 30-Day Surge Backtest Simulator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from .capacity_engine import compute_erlang_c_metrics, simulate_capacity_horizon
from .config import (
    BED_CONVERSION_COST_INR,
    BEDS_PER_FLOAT_NURSE,
    DEPARTMENT_LABELS,
    DEPARTMENTS,
    FLOAT_NURSE_COST_INR,
    MAX_CONVERTIBLE_GENERAL_TO_FEVER,
    MAX_CONVERTIBLE_GENERAL_TO_PED,
    OPD_CAPACITY,
    TOTAL_FLOAT_NURSES_PER_DAY,
    WARD_BEDS,
    WARD_LABELS,
    WARDS,
)


def solve_capacity_milp(
    forecast_days: List[Dict[str, Any]],
    baseline_capacity: Dict[str, Any],
    staff_overrides: Optional[Dict[str, Any]] = None,
    budget_limit_inr: Optional[float] = None,
    capacity_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Solve a Mixed-Integer Linear Program (OR-Tools CBC) across the forecast horizon
    to minimize OPD wait times, unmet slots, and ward bed overflow subject to real
    hospital constraints (max extra OPD sessions, float nurse pool, convertible beds).
    """
    solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("OR-Tools CBC solver unavailable")

    float_pool = int((capacity_config or {}).get("float_nurses_pool", TOTAL_FLOAT_NURSES_PER_DAY))
    cap_days = baseline_capacity["days"]
    n_days = len(cap_days)

    # Decision variables
    z_opd: Dict[tuple, pywraplp.Variable] = {}  # (d_idx, dept, k_extra) -> binary
    float_nurses: Dict[tuple, pywraplp.Variable] = {}  # (d_idx, ward) -> int
    conv_fever: Dict[int, pywraplp.Variable] = {}
    conv_ped: Dict[int, pywraplp.Variable] = {}
    unmet_beds: Dict[tuple, pywraplp.Variable] = {}
    safety_excess: Dict[tuple, pywraplp.Variable] = {}

    objective = solver.Objective()
    total_cost_expr = []

    for d_idx, day_cap in enumerate(cap_days):
        # 1. Exact Erlang-C discrete choice per department
        for dept in DEPARTMENTS:
            cfg = OPD_CAPACITY[dept]
            opd_info = day_cap["opd"][dept]
            base_docs = int(opd_info["doctors"])  # already includes Sunday/scenario doctor_delta
            arrivals = float(opd_info["forecast_arrivals"])

            choice_vars = []
            for k in range(cfg.max_extra_sessions + 1):
                var = solver.BoolVar(f"z_{d_idx}_{dept}_{k}")
                z_opd[(d_idx, dept, k)] = var
                choice_vars.append(var)

                ec = compute_erlang_c_metrics(
                    daily_arrivals=arrivals,
                    doctors=base_docs + k,
                    mean_consult_minutes=cfg.mean_consult_minutes,
                    peak_hour_share=cfg.peak_hour_share,
                    shift_hours=cfg.shift_hours,
                )
                excess_wait = max(0.0, ec["avg_wait_minutes"] - cfg.target_wait_minutes)
                # Penalize wait above threshold, mild weight on wait itself, slot shortage, and session cost
                cost_inr = k * cfg.extra_session_cost_inr
                penalty = (
                    85.0 * excess_wait
                    + 45.0 * ec["slot_shortage"]
                    + 1.5 * ec["avg_wait_minutes"]
                    + 0.004 * cost_inr
                )
                objective.SetCoefficient(var, penalty)
                if k > 0:
                    total_cost_expr.append(cost_inr * var)

            # Exactly one option k chosen
            solver.Add(solver.Sum(choice_vars) == 1)

        # 2. Convertible beds & float nurses for wards
        conv_fever[d_idx] = solver.IntVar(0, MAX_CONVERTIBLE_GENERAL_TO_FEVER, f"conv_fever_{d_idx}")
        conv_ped[d_idx] = solver.IntVar(0, MAX_CONVERTIBLE_GENERAL_TO_PED, f"conv_ped_{d_idx}")
        objective.SetCoefficient(conv_fever[d_idx], 0.004 * BED_CONVERSION_COST_INR + 4.0)
        objective.SetCoefficient(conv_ped[d_idx], 0.004 * BED_CONVERSION_COST_INR + 4.0)
        total_cost_expr.append(BED_CONVERSION_COST_INR * conv_fever[d_idx])
        total_cost_expr.append(BED_CONVERSION_COST_INR * conv_ped[d_idx])

        nurse_vars_today = []
        for w in WARDS:
            fn = solver.IntVar(0, float_pool, f"fn_{d_idx}_{w}")
            float_nurses[(d_idx, w)] = fn
            nurse_vars_today.append(fn)
            objective.SetCoefficient(fn, 0.004 * FLOAT_NURSE_COST_INR + 3.0)
            total_cost_expr.append(FLOAT_NURSE_COST_INR * fn)

            ub = solver.NumVar(0.0, 500.0, f"unmet_{d_idx}_{w}")
            se = solver.NumVar(0.0, 500.0, f"safe_{d_idx}_{w}")
            unmet_beds[(d_idx, w)] = ub
            safety_excess[(d_idx, w)] = se

            objective.SetCoefficient(ub, 1200.0)
            objective.SetCoefficient(se, 110.0)

            w_info = day_cap["wards"][w]
            proj_demand = float(w_info["projected_bed_demand"])
            base_eff = float(w_info["effective_beds"])

            conv_term = 0
            if w == "General_Ward":
                conv_term = -conv_fever[d_idx] - conv_ped[d_idx]
            elif w == "Fever_Isolation":
                conv_term = conv_fever[d_idx]
            elif w == "Pediatrics_Ward":
                conv_term = conv_ped[d_idx]

            eff_cap_expr = base_eff + conv_term + BEDS_PER_FLOAT_NURSE * fn

            # Hard physical capacity balance with slack unmet_beds
            solver.Add(proj_demand - ub <= eff_cap_expr)
            # Soft 90% safety utilization target
            solver.Add(proj_demand - se <= 0.90 * eff_cap_expr)

        # Pool constraint on float nurses
        solver.Add(solver.Sum(nurse_vars_today) <= float_pool)

    if budget_limit_inr is not None and total_cost_expr:
        solver.Add(solver.Sum(total_cost_expr) <= float(budget_limit_inr))

    objective.SetMinimization()
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return {
            "solver_status": "INFEASIBLE",
            "daily_plan": [],
            "action_cards": [],
            "total_estimated_cost_inr": 0,
        }

    daily_plan: List[Dict[str, Any]] = []
    action_cards: List[Dict[str, Any]] = []
    total_cost_inr = 0

    for d_idx, day_cap in enumerate(cap_days):
        h = int(day_cap["horizon_day"])
        dt = day_cap["date"]
        extra_sessions: Dict[str, int] = {}

        for dept in DEPARTMENTS:
            cfg = OPD_CAPACITY[dept]
            chosen_k = 0
            for k in range(cfg.max_extra_sessions + 1):
                if z_opd[(d_idx, dept, k)].solution_value() > 0.5:
                    chosen_k = k
                    break
            extra_sessions[dept] = chosen_k
            if chosen_k > 0:
                opd_before = day_cap["opd"][dept]
                ec_after = compute_erlang_c_metrics(
                    daily_arrivals=float(opd_before["forecast_arrivals"]),
                    doctors=int(opd_before["doctors"]) + chosen_k,
                    mean_consult_minutes=cfg.mean_consult_minutes,
                    peak_hour_share=cfg.peak_hour_share,
                    shift_hours=cfg.shift_hours,
                )
                cost = chosen_k * cfg.extra_session_cost_inr
                total_cost_inr += cost
                action_cards.append(
                    {
                        "card_id": f"opd_{h}_{dept}",
                        "horizon_day": h,
                        "date": dt,
                        "category": "OPD_SESSION",
                        "resource": dept,
                        "resource_label": DEPARTMENT_LABELS[dept],
                        "title": f"Add {chosen_k} Evening OPD Session{'s' if chosen_k > 1 else ''} in {DEPARTMENT_LABELS[dept]}",
                        "detail": (
                            f"Adds +{chosen_k * cfg.slots_per_extra_session} slots on {dt}. "
                            f"Peak wait drops from {opd_before['avg_wait_minutes']} min to {ec_after['avg_wait_minutes']} min "
                            f"(util {opd_before['utilization_pct']}% -> {ec_after['utilization_pct']}%)."
                        ),
                        "wait_before_min": opd_before["avg_wait_minutes"],
                        "wait_after_min": ec_after["avg_wait_minutes"],
                        "cost_inr": cost,
                        "action_payload": {
                            "horizon_day": h,
                            "extra_sessions": {dept: chosen_k},
                        },
                    }
                )

        c_fev = int(round(conv_fever[d_idx].solution_value()))
        c_ped = int(round(conv_ped[d_idx].solution_value()))
        fn_map = {w: int(round(float_nurses[(d_idx, w)].solution_value())) for w in WARDS}

        if c_fev > 0:
            cost = c_fev * BED_CONVERSION_COST_INR
            total_cost_inr += cost
            w_before = day_cap["wards"]["Fever_Isolation"]
            action_cards.append(
                {
                    "card_id": f"conv_fever_{h}",
                    "horizon_day": h,
                    "date": dt,
                    "category": "BED_CONVERSION",
                    "resource": "Fever_Isolation",
                    "resource_label": WARD_LABELS["Fever_Isolation"],
                    "title": f"Convert {c_fev} General Ward Beds to Fever Isolation",
                    "detail": (
                        f"Reallocates {c_fev} flex beds on {dt} to absorb projected demand of "
                        f"{w_before['projected_bed_demand']} patients (baseline cap {w_before['effective_beds']})."
                    ),
                    "cost_inr": cost,
                    "action_payload": {
                        "horizon_day": h,
                        "convert_gen_to_fever": c_fev,
                    },
                }
            )

        if c_ped > 0:
            cost = c_ped * BED_CONVERSION_COST_INR
            total_cost_inr += cost
            w_before = day_cap["wards"]["Pediatrics_Ward"]
            action_cards.append(
                {
                    "card_id": f"conv_ped_{h}",
                    "horizon_day": h,
                    "date": dt,
                    "category": "BED_CONVERSION",
                    "resource": "Pediatrics_Ward",
                    "resource_label": WARD_LABELS["Pediatrics_Ward"],
                    "title": f"Convert {c_ped} General Ward Beds to Pediatrics",
                    "detail": (
                        f"Expands Pediatrics capacity by +{c_ped} flex beds on {dt} "
                        f"(demand {w_before['projected_bed_demand']} vs baseline {w_before['effective_beds']})."
                    ),
                    "cost_inr": cost,
                    "action_payload": {
                        "horizon_day": h,
                        "convert_gen_to_ped": c_ped,
                    },
                }
            )

        for w, n_fn in fn_map.items():
            if n_fn > 0:
                cost = n_fn * FLOAT_NURSE_COST_INR
                total_cost_inr += cost
                w_before = day_cap["wards"][w]
                action_cards.append(
                    {
                        "card_id": f"nurse_{h}_{w}",
                        "horizon_day": h,
                        "date": dt,
                        "category": "FLOAT_NURSE",
                        "resource": w,
                        "resource_label": WARD_LABELS[w],
                        "title": f"Deploy {n_fn} Float Nurse{'s' if n_fn > 1 else ''} to {WARD_LABELS[w]}",
                        "detail": (
                            f"Unlocks +{n_fn * BEDS_PER_FLOAT_NURSE} staffed surge beds on {dt} "
                            f"(projected {w_before['projected_bed_demand']} pts, baseline {w_before['utilization_pct']}% util)."
                        ),
                        "cost_inr": cost,
                        "action_payload": {
                            "horizon_day": h,
                            "float_nurses": {w: n_fn},
                        },
                    }
                )

        daily_plan.append(
            {
                "horizon_day": h,
                "date": dt,
                "extra_sessions": extra_sessions,
                "convert_gen_to_fever": c_fev,
                "convert_gen_to_ped": c_ped,
                "float_nurses": fn_map,
            }
        )

    return {
        "solver_status": "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE",
        "solver_engine": "Google OR-Tools CBC MILP",
        "daily_plan": daily_plan,
        "action_cards": action_cards,
        "total_estimated_cost_inr": int(total_cost_inr),
    }


def merge_approved_cards_into_plan(
    action_cards: List[Dict[str, Any]],
    approved_card_ids: List[str],
) -> List[Dict[str, Any]]:
    """Aggregate selected approval cards into per-day `plan_actions` for capacity simulation."""
    approved_set = set(approved_card_ids)
    by_day: Dict[int, Dict[str, Any]] = {}

    for card in action_cards:
        if card["card_id"] not in approved_set:
            continue
        payload = card["action_payload"]
        h = int(payload["horizon_day"])
        entry = by_day.setdefault(
            h,
            {
                "horizon_day": h,
                "extra_sessions": {},
                "convert_gen_to_fever": 0,
                "convert_gen_to_ped": 0,
                "float_nurses": {},
            },
        )
        for dept, k in payload.get("extra_sessions", {}).items():
            entry["extra_sessions"][dept] = entry["extra_sessions"].get(dept, 0) + int(k)
        entry["convert_gen_to_fever"] += int(payload.get("convert_gen_to_fever", 0))
        entry["convert_gen_to_ped"] += int(payload.get("convert_gen_to_ped", 0))
        for w, n_fn in payload.get("float_nurses", {}).items():
            entry["float_nurses"][w] = entry["float_nurses"].get(w, 0) + int(n_fn)

    return list(by_day.values())


def run_30_day_surge_backtest(
    ops_df: pd.DataFrame,
    forecaster: Any,
) -> Dict[str, Any]:
    """
    Evaluate decision impact over 30 historical high-surge days in the held-out test period:
    compares Static Staffing vs. CareFlow Forecast + OR-Tools MILP Prescriptive Plan.
    """
    # Focus on the final 240 days (test window) and pick the top 30 surge days (by Total OPD + bed stress)
    n = len(ops_df)
    start_idx = max(60, int(n * 0.78))
    window = ops_df.iloc[start_idx : n - 3].copy()
    window["surge_score"] = (
        window["Total"] / window["Total"].mean()
        + window["util_Total_Beds"] / 100.0
        + window["util_Fever_Isolation"] / 100.0
    )
    top_indices = list(window.sort_values("surge_score", ascending=False).head(30).index)
    top_indices.sort()

    static_waits: List[float] = []
    opt_waits: List[float] = []
    static_overflow_days = 0
    opt_overflow_days = 0
    static_unmet_bed_pts = 0.0
    opt_unmet_bed_pts = 0.0
    static_unmet_slots = 0.0
    opt_unmet_slots = 0.0

    for target_idx in top_indices:
        # Forecast 1 day ahead from origin = target_idx - 1 (realistic operational decision 24h ahead)
        origin_idx = int(target_idx - 1)
        fc = forecaster.forecast_horizon(ops_df, horizon_days=1, origin_idx=origin_idx)
        # Construct cohort snapshot from actual day at origin_idx
        row_orig = ops_df.iloc[origin_idx]
        # Approximate active cohort from observed ward occupancies on origin_idx
        cohorts_snapshot = pd.DataFrame(
            {
                "remaining_los_days": [1, 2, 3, 4, 5],
                **{w: [float(row_orig[f"occ_{w}"]) / 5.0] * 5 for w in WARDS},
            }
        )

        # Solve MILP on the forecast (q90 surge-aware)
        fc_cap = simulate_capacity_horizon(fc["days"], cohorts_snapshot, quantile_key="q90")
        milp = solve_capacity_milp(fc["days"], fc_cap)

        # Evaluate BOTH Static Staffing and MILP-Approved Staffing against ACTUAL realized demand on target_idx
        actual_row = ops_df.iloc[target_idx]
        actual_day_fc = [
            {
                "horizon_day": 1,
                "date": str(pd.Timestamp(actual_row["date"]).date()),
                "day_name": pd.Timestamp(actual_row["date"]).strftime("%a"),
                "series": {
                    s: {"q50": float(actual_row[s]), "q80": float(actual_row[s]), "q90": float(actual_row[s])}
                    for s in ["Total", *DEPARTMENTS, *list(actual_row.index if False else [])]
                },
            }
        ]
        # Fill full series dict cleanly
        from .config import ALL_SERIES

        actual_day_fc[0]["series"] = {
            s: {"q50": float(actual_row[s]), "q80": float(actual_row[s]), "q90": float(actual_row[s])}
            for s in ALL_SERIES
        }

        res_static = simulate_capacity_horizon(actual_day_fc, cohorts_snapshot, quantile_key="q90", plan_actions=[])
        res_opt = simulate_capacity_horizon(
            actual_day_fc, cohorts_snapshot, quantile_key="q90", plan_actions=milp["daily_plan"]
        )

        s_sum = res_static["days"][0]["summary"]
        o_sum = res_opt["days"][0]["summary"]

        static_waits.append(s_sum["peak_dept_wait_minutes"])
        opt_waits.append(o_sum["peak_dept_wait_minutes"])
        static_unmet_slots += s_sum["total_opd_slot_shortage"]
        opt_unmet_slots += o_sum["total_opd_slot_shortage"]
        static_unmet_bed_pts += s_sum["total_bed_shortage"]
        opt_unmet_bed_pts += o_sum["total_bed_shortage"]
        if s_sum["total_bed_shortage"] > 0.5:
            static_overflow_days += 1
        if o_sum["total_bed_shortage"] > 0.5:
            opt_overflow_days += 1

    mean_static_wait = float(np.mean(static_waits))
    mean_opt_wait = float(np.mean(opt_waits))
    wait_reduction_pct = 100.0 * (mean_static_wait - mean_opt_wait) / max(mean_static_wait, 1e-6)
    overflow_day_reduction_pct = (
        100.0 * (static_overflow_days - opt_overflow_days) / max(static_overflow_days, 1)
        if static_overflow_days > 0
        else 0.0
    )
    bed_shortage_reduction_pct = (
        100.0 * (static_unmet_bed_pts - opt_unmet_bed_pts) / max(static_unmet_bed_pts, 1e-6)
        if static_unmet_bed_pts > 0
        else 0.0
    )
    slot_reduction_pct = (
        100.0 * (static_unmet_slots - opt_unmet_slots) / max(static_unmet_slots, 1e-6)
        if static_unmet_slots > 0
        else 0.0
    )

    return {
        "surge_days_evaluated": len(top_indices),
        "static_staffing": {
            "mean_peak_opd_wait_min": round(mean_static_wait, 1),
            "bed_overflow_days": int(static_overflow_days),
            "total_unmet_bed_patient_days": round(static_unmet_bed_pts, 1),
            "total_unmet_opd_slots": round(static_unmet_slots, 1),
        },
        "careflow_milp_approved": {
            "mean_peak_opd_wait_min": round(mean_opt_wait, 1),
            "bed_overflow_days": int(opt_overflow_days),
            "total_unmet_bed_patient_days": round(opt_unmet_bed_pts, 1),
            "total_unmet_opd_slots": round(opt_unmet_slots, 1),
        },
        "impact": {
            "opd_wait_reduction_pct": round(wait_reduction_pct, 1),
            "bed_overflow_days_reduction_pct": round(overflow_day_reduction_pct, 1),
            "unmet_bed_patient_days_reduction_pct": round(bed_shortage_reduction_pct, 1),
            "unmet_opd_slots_reduction_pct": round(slot_reduction_pct, 1),
        },
    }
