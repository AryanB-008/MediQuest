"use client";

import React from "react";
import { Award, Database, ShieldCheck, TrendingDown } from "lucide-react";
import type { EvaluationResponse } from "@/lib/types";

interface EvaluationPanelProps {
  evaluation: EvaluationResponse;
}

export default function EvaluationPanel({ evaluation }: EvaluationPanelProps) {
  const { forecasting_evaluation: fcEval, surge_backtest_30d: bt, data_provenance: prov } =
    evaluation;

  return (
    <div className="space-y-5">
      {/* Two-Part Evaluation Row */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        {/* Forecasting Accuracy & Pinball Loss Comparison */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <div className="flex items-center gap-2">
                <Award className="h-4 w-4 text-indigo-600" />
                <h2 className="text-base font-semibold text-slate-900">
                  Out-of-Sample Forecast Evaluation (MAE &amp; Surge Pinball Loss)
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Chronological test window {fcEval.split.test_start} to {fcEval.split.test_end} (
                {fcEval.split.horizons}, {fcEval.split.test_forecast_points} forecast origins).
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-semibold">Hierarchy Level</th>
                  <th className="py-2 pr-3 font-semibold">Model</th>
                  <th className="py-2 pr-3 font-semibold">MAE</th>
                  <th className="py-2 pr-3 font-semibold">RMSE</th>
                  <th className="py-2 pr-3 font-semibold">WAPE %</th>
                  <th className="py-2 pr-3 font-semibold">Pinball-80</th>
                  <th className="py-2 pr-3 font-semibold">Pinball-90</th>
                  <th className="py-2 font-semibold">P90 Cov.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {fcEval.comparison.map((row) => (
                  <React.Fragment key={row.level}>
                    <tr className="text-slate-500">
                      <td className="py-2 pr-3 font-medium text-slate-800" rowSpan={3}>
                        {row.level}
                      </td>
                      <td className="py-2 pr-3">Seasonal Naive</td>
                      <td className="py-2 pr-3">{row.seasonal_naive.mae}</td>
                      <td className="py-2 pr-3">{row.seasonal_naive.rmse}</td>
                      <td className="py-2 pr-3">{row.seasonal_naive.wape_pct}%</td>
                      <td className="py-2 pr-3">{row.seasonal_naive.pinball_80}</td>
                      <td className="py-2 pr-3">{row.seasonal_naive.pinball_90}</td>
                      <td className="py-2">{row.seasonal_naive.p90_coverage_pct}%</td>
                    </tr>
                    <tr className="text-slate-600">
                      <td className="py-2 pr-3">Standard Flat LightGBM</td>
                      <td className="py-2 pr-3">{row.standard_flat_lgbm.mae}</td>
                      <td className="py-2 pr-3">{row.standard_flat_lgbm.rmse}</td>
                      <td className="py-2 pr-3">{row.standard_flat_lgbm.wape_pct}%</td>
                      <td className="py-2 pr-3">{row.standard_flat_lgbm.pinball_80}</td>
                      <td className="py-2 pr-3">{row.standard_flat_lgbm.pinball_90}</td>
                      <td className="py-2">{row.standard_flat_lgbm.p90_coverage_pct}%</td>
                    </tr>
                    <tr className="bg-indigo-50/50 font-semibold text-indigo-950">
                      <td className="py-2 pr-3 text-indigo-700">
                        CareFlow Hierarchical CQR
                      </td>
                      <td className="py-2 pr-3">{row.careflow_hierarchical_quantile.mae}</td>
                      <td className="py-2 pr-3">{row.careflow_hierarchical_quantile.rmse}</td>
                      <td className="py-2 pr-3">{row.careflow_hierarchical_quantile.wape_pct}%</td>
                      <td className="py-2 pr-3">{row.careflow_hierarchical_quantile.pinball_80}</td>
                      <td className="py-2 pr-3">{row.careflow_hierarchical_quantile.pinball_90}</td>
                      <td className="py-2">{row.careflow_hierarchical_quantile.p90_coverage_pct}%</td>
                    </tr>
                  </React.Fragment>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* 30-Day Surge Backtest Decision Impact */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <TrendingDown className="h-4 w-4 text-emerald-600" />
            <h2 className="text-base font-semibold text-slate-900">
              30-Day Surge Backtest Impact
            </h2>
          </div>
          <p className="mb-4 text-xs text-slate-500">
            Static baseline staffing vs. CareFlow Forecast + OR-Tools MILP across the top{" "}
            {bt.surge_days_evaluated} historical surge days.
          </p>

          <div className="space-y-3">
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3">
              <div className="text-[11px] font-medium text-emerald-800">
                Peak OPD Wait Time Reduction
              </div>
              <div className="mt-0.5 flex items-baseline justify-between">
                <span className="text-xl font-bold text-emerald-700">
                  -{bt.impact.opd_wait_reduction_pct}%
                </span>
                <span className="text-xs text-slate-600">
                  {bt.static_staffing.mean_peak_opd_wait_min}m →{" "}
                  {bt.careflow_milp_approved.mean_peak_opd_wait_min}m
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-3">
              <div className="text-[11px] font-medium text-indigo-800">
                Bed Overflow Days Eliminated
              </div>
              <div className="mt-0.5 flex items-baseline justify-between">
                <span className="text-xl font-bold text-indigo-700">
                  -{bt.impact.bed_overflow_days_reduction_pct}%
                </span>
                <span className="text-xs text-slate-600">
                  {bt.static_staffing.bed_overflow_days}/30d →{" "}
                  {bt.careflow_milp_approved.bed_overflow_days}/30d
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
              <div className="text-[11px] font-medium text-slate-600">
                Unmet Bed Patient-Days &amp; OPD Slots
              </div>
              <div className="mt-1 flex justify-between text-xs text-slate-700">
                <span>
                  Bed-days: {bt.static_staffing.total_unmet_bed_patient_days} →{" "}
                  <strong className="text-emerald-700">
                    {bt.careflow_milp_approved.total_unmet_bed_patient_days}
                  </strong>
                </span>
                <span>
                  OPD slots: {bt.static_staffing.total_unmet_opd_slots} →{" "}
                  <strong className="text-emerald-700">
                    {bt.careflow_milp_approved.total_unmet_opd_slots}
                  </strong>
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Horizon Breakdown & Per-Series Coverage */}
      {(fcEval.by_horizon || fcEval.per_series) && (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
          {fcEval.by_horizon && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="mb-1 text-sm font-semibold text-slate-900">
                Multi-Horizon Skill Decay (Total Hospital: 1d → 14d)
              </h3>
              <p className="mb-3 text-xs text-slate-500">
                Comparison of CareFlow MinT+CQR vs. baselines across forecast horizons.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 pr-3">Horizon</th>
                      <th className="py-1.5 pr-3">Naive MAE</th>
                      <th className="py-1.5 pr-3">CareFlow MAE</th>
                      <th className="py-1.5 pr-3">Flat Pinball-90</th>
                      <th className="py-1.5 pr-3">CareFlow Pinball-90</th>
                      <th className="py-1.5">P90 Cov.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {fcEval.by_horizon.map((h) => (
                      <tr key={h.horizon_day}>
                        <td className="py-1.5 pr-3 font-semibold text-slate-900">
                          Day +{h.horizon_day}
                        </td>
                        <td className="py-1.5 pr-3 text-slate-500">{h.naive_mae}</td>
                        <td className="py-1.5 pr-3 font-semibold text-indigo-700">
                          {h.careflow_mae}
                        </td>
                        <td className="py-1.5 pr-3 text-slate-500">{h.flat_pinball_90}</td>
                        <td className="py-1.5 pr-3 font-semibold text-emerald-700">
                          {h.careflow_pinball_90}
                        </td>
                        <td className="py-1.5">{h.p90_coverage_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {fcEval.per_series && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="mb-1 text-sm font-semibold text-slate-900">
                Per-Series Surge Calibration (Departments &amp; IDSP Ailments)
              </h3>
              <p className="mb-3 text-xs text-slate-500">
                Individual series MAE, Pinball-90 loss, and empirical 90% coverage.
              </p>
              <div className="grid max-h-48 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
                {Object.entries(fcEval.per_series).map(([sName, stats]) => (
                  <div
                    key={sName}
                    className="rounded-xl border border-slate-100 bg-slate-50 p-2.5 text-xs"
                  >
                    <div className="font-semibold text-slate-900">{sName.replaceAll("_", " ")}</div>
                    <div className="mt-1 flex justify-between text-[11px] text-slate-600">
                      <span>MAE: {stats.careflow_mae} (Naive {stats.naive_mae})</span>
                      <span className="font-semibold text-indigo-700">
                        PB90: {stats.careflow_pinball_90}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Data Provenance & Governance */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <Database className="h-4 w-4 text-slate-700" />
          <h3 className="text-sm font-semibold text-slate-900">
            Dataset Provenance, Licensing &amp; Responsible AI Boundary
          </h3>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {prov.map((p) => (
            <div key={p.source} className="rounded-xl border border-slate-100 bg-slate-50 p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-900">{p.source}</span>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                  <ShieldCheck className="h-3 w-3" />
                  Zero PII
                </span>
              </div>
              <div className="mt-1 text-[11px] font-medium text-indigo-700">{p.license}</div>
              <p className="mt-1 text-[11px] text-slate-600">{p.role}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
