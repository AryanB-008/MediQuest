"""Generate publication-quality 300-DPI figures from real CareFlow data, forecasts, SHAP, MILP, and backtests."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.capacity_engine import simulate_capacity_horizon
from backend.app.data_pipeline import fetch_open_meteo_future_forecast, load_or_build_dataset
from backend.app.forecasting import CareFlowForecaster, MODEL_DIR
from backend.app.optimizer import solve_capacity_milp

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def make_fig1_exogenous_syndromic(ops: pd.DataFrame) -> None:
    df = ops.tail(365).copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 4.6), dpi=300)
    fig.subplots_adjust(hspace=0.45)

    # Panel A: 12-month real Lucknow Rainfall & AQI
    ax1.bar(df["date"], df["rainfall_mm"], color="#0284C7", alpha=0.55, width=1.2, label="Daily Rainfall (mm)")
    ax1.set_ylabel("Rainfall (mm)", color="#0284C7")
    ax1.tick_params(axis="y", labelcolor="#0284C7")
    ax1.set_title("A. Real Lucknow Exogenous Signals (Open-Meteo, Last 12 Months)")
    ax1.grid(True, axis="y", alpha=0.6)

    ax1b = ax1.twinx()
    ax1b.plot(df["date"], df["aqi"].rolling(7, min_periods=1).mean(), color="#DC2626", lw=1.6, label="7d Mean CPCB AQI")
    ax1b.set_ylabel("CPCB AQI (7d mean)", color="#DC2626")
    ax1b.tick_params(axis="y", labelcolor="#DC2626")
    ax1b.spines["top"].set_visible(False)
    ax1.spines["top"].set_visible(False)

    # Panel B: 60-day monsoon-to-post-monsoon zoom showing IDSP S-form leading P-form visits
    win = ops[(ops["date"] >= "2026-09-10") & (ops["date"] <= "2026-11-15")].copy()
    ax2.plot(win["date"], win["S_Acute_Febrile_Syndrome"], color="#D97706", lw=1.8, linestyle="--", label="IDSP S-Form: Acute Febrile Syndrome (Leading)")
    ax2.plot(win["date"], win["Febrile_Viral"], color="#4338CA", lw=2.0, label="Hospital P-Form: Febrile Viral OPD Visits (3–5d Lagged)")
    ax2.set_title("B. IDSP Syndromic ('S'-Form) Surge Leading Presumptive ('P'-Form) Visits")
    ax2.set_ylabel("Daily Cases / Visits")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig1_exogenous_syndromic.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_forecast_shap(ops: pd.DataFrame, fc: CareFlowForecaster, live_w) -> dict:
    fc14 = fc.forecast_horizon(ops, horizon_days=14, live_forecast_weather=live_w)
    hist = ops.tail(14)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(wspace=0.48)

    h_dates = pd.to_datetime(hist["date"])
    f_dates = pd.to_datetime([d["date"] for d in fc14["days"]])
    q10 = [d["series"]["Total"]["q10"] for d in fc14["days"]]
    q50 = [d["series"]["Total"]["q50"] for d in fc14["days"]]
    q90 = [d["series"]["Total"]["q90"] for d in fc14["days"]]

    ax1.plot(h_dates, hist["Total"], color="#0F172A", lw=2.0, marker="o", ms=3, label="Observed Total OPD")
    ax1.fill_between(f_dates, q10, q90, color="#6366F1", alpha=0.18, label="CQR 10th–90th Surge Band")
    ax1.plot(f_dates, q50, color="#4338CA", lw=2.1, marker="o", ms=3, label="Median Forecast (q50)")
    ax1.plot(f_dates, q90, color="#E11D48", lw=1.6, ls="--", label="90th Percentile Bound (q90)")
    ax1.axhline(450, color="#D97706", ls=":", lw=1.4, label="Baseline Shift Cap (~450/d)")
    ax1.set_title("A. 14-Day Coherent Forecast (MinT + CQR)")
    ax1.set_ylabel("Daily Total Hospital Visits")
    ax1.tick_params(axis="x", rotation=30, labelsize=7.5)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: TreeSHAP driver breakdown on peak forecast day
    peak_day = max(fc14["days"], key=lambda d: d["series"]["Total"]["q90"])
    groups = peak_day["shap_drivers_total"]["driver_groups"][::-1]
    labels = [g["driver"].replace(" Leading Signals", "").replace(" Momentum", "") for g in groups]
    shares = [g["share_pct"] for g in groups]
    colors = ["#4338CA" if g["shap_visits"] >= 0 else "#059669" for g in groups]

    bars = ax2.barh(labels, shares, color=colors, height=0.58)
    for bar, g in zip(bars, groups):
        sign = "+" if g["shap_visits"] >= 0 else ""
        ax2.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{g['share_pct']}% ({sign}{g['shap_visits']})",
            va="center",
            fontsize=7.5,
            color="#0F172A",
        )
    ax2.set_xlim(0, max(shares) + 22)
    ax2.set_xlabel("SHAP Attribution Share (%)")
    ax2.set_title(f"B. TreeSHAP Drivers ({peak_day['date']})")
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig2_forecast_shap.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return fc14


def make_fig3_capacity_milp(ops: pd.DataFrame, cohorts: pd.DataFrame, fc: CareFlowForecaster, live_w) -> None:
    fc7 = fc.forecast_horizon(ops, horizon_days=7, live_forecast_weather=live_w)
    cap_base = simulate_capacity_horizon(fc7["days"], cohorts, quantile_key="q90")
    milp = solve_capacity_milp(fc7["days"], cap_base)
    cap_mit = simulate_capacity_horizon(fc7["days"], cohorts, quantile_key="q90", plan_actions=milp["daily_plan"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    labels = [f"{d['date'][5:]}\n({d['day_name']})" for d in cap_base["days"]]
    x = np.arange(len(labels))
    w = 0.36
    wait_b = [d["opd"]["GenMed"]["avg_wait_minutes"] for d in cap_base["days"]]
    wait_a = [d["opd"]["GenMed"]["avg_wait_minutes"] for d in cap_mit["days"]]

    ax1.bar(x - w / 2, wait_b, width=w, color="#FB7185", label="Static Staffing")
    ax1.bar(x + w / 2, wait_a, width=w, color="#10B981", label="After OR-Tools MILP")
    ax1.axhline(22.0, color="#D97706", ls="--", lw=1.3, label="SLA Target (22 min)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Peak-Hour Wait (Minutes)")
    ax1.set_title("A. Erlang-C GenMed OPD Wait (q90 Surge)")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Pick the ward with highest peak baseline utilization so MILP flex is clearly visible
    wards_list = list(cap_base["days"][0]["wards"].keys())
    peak_ward = max(
        wards_list,
        key=lambda wn: max(d["wards"][wn]["utilization_pct"] for d in cap_base["days"]),
    )
    bed_dem = [d["wards"][peak_ward]["projected_bed_demand"] for d in cap_base["days"]]
    cap_b = [d["wards"][peak_ward]["effective_beds"] for d in cap_base["days"]]
    cap_m = [d["wards"][peak_ward]["effective_beds"] for d in cap_mit["days"]]
    base_cap_num = int(cap_b[0])

    ax2.bar(x, bed_dem, width=0.52, color="#6366F1", alpha=0.82, label="LOS Projected Bed Demand")
    ax2.step(x, cap_b, where="mid", color="#E11D48", ls="--", lw=1.8, label=f"Baseline Beds ({base_cap_num})")
    ax2.step(x, cap_m, where="mid", color="#059669", lw=2.2, label="Effective Beds (MILP Flex + Nurses)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylim(0, max(max(bed_dem), max(cap_m)) * 1.24)
    ax2.set_ylabel(f"Inpatient Beds ({peak_ward.replace('_', ' ')})")
    ax2.set_title(f"B. Two-Stage LOS Flow ({peak_ward.replace('_', ' ')})")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig3_capacity_milp.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4_eval_backtest(fc: CareFlowForecaster, bt: dict) -> None:
    comp = fc.evaluation_report["comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300)
    fig.subplots_adjust(wspace=0.32)

    levels = [r["level"].replace(" Average", "\nAvg").replace(" Hospital", "\nHosp") for r in comp]
    naive_p90 = [r["seasonal_naive"]["pinball_90"] for r in comp]
    flat_p90 = [r["standard_flat_lgbm"]["pinball_90"] for r in comp]
    cf_p90 = [r["careflow_hierarchical_quantile"]["pinball_90"] for r in comp]

    x = np.arange(len(levels))
    w = 0.25
    ax1.bar(x - w, naive_p90, width=w, color="#94A3B8", label="Seasonal Naive")
    ax1.bar(x, flat_p90, width=w, color="#F59E0B", label="Flat LightGBM")
    ax1.bar(x + w, cf_p90, width=w, color="#4338CA", label="CareFlow MinT + CQR")
    ax1.set_xticks(x)
    ax1.set_xticklabels(levels, fontsize=8)
    ax1.set_ylabel("Pinball-90 Loss (Lower is Better)")
    ax1.set_title("A. Surge Tail Accuracy Across Hierarchy")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 30-day surge backtest relative improvement
    st = bt["static_staffing"]
    cf = bt["careflow_milp_approved"]
    imp = bt["impact"]

    cats = ["Peak OPD Wait\n(min)", "Bed Overflow\nDays (/30)", "Unmet Bed\nPatient-Days", "Unmet OPD\nSlots (/10)"]
    s_vals = [st["mean_peak_opd_wait_min"], st["bed_overflow_days"], st["total_unmet_bed_patient_days"] / 10.0, st["total_unmet_opd_slots"] / 10.0]
    c_vals = [cf["mean_peak_opd_wait_min"], cf["bed_overflow_days"], cf["total_unmet_bed_patient_days"] / 10.0, cf["total_unmet_opd_slots"] / 10.0]
    cats = ["Peak Wait\n(min)", "Overflow\nDays (/30)", "Unmet Bed-d\n(x10)", "Unmet Slots\n(x10)"]
    pcts = [
        f"-{imp['opd_wait_reduction_pct']}%",
        f"-{imp['bed_overflow_days_reduction_pct']}%",
        f"-{imp['unmet_bed_patient_days_reduction_pct']}%",
        f"-{imp['unmet_opd_slots_reduction_pct']}%",
    ]

    xb = np.arange(len(cats))
    ax2.bar(xb - 0.18, s_vals, width=0.36, color="#FB7185", label="Static Staffing")
    ax2.bar(xb + 0.18, c_vals, width=0.36, color="#10B981", label="CareFlow MILP Approved")
    for idx, (sv, pct) in enumerate(zip(s_vals, pcts)):
        ax2.text(idx, sv + 1.2, pct, ha="center", fontsize=8, fontweight="bold", color="#047857")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylim(0, max(s_vals) * 1.30)
    ax2.set_title("B. 30-Day Historical Surge Backtest Impact")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.3, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig4_eval_backtest.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ops, cohorts = load_or_build_dataset()
    fc = CareFlowForecaster.load_or_train(ops)
    live_w = fetch_open_meteo_future_forecast(14)
    with open(MODEL_DIR / "backtest_30d.json") as f:
        bt = json.load(f)

    make_fig1_exogenous_syndromic(ops)
    make_fig2_forecast_shap(ops, fc, live_w)
    make_fig3_capacity_milp(ops, cohorts, fc, live_w)
    make_fig4_eval_backtest(fc, bt)
    print("Generated 4 figures in", OUT_DIR)
