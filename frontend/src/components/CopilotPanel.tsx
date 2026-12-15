"use client";

import React, { useMemo, useState } from "react";
import { Bot, Send, SlidersHorizontal, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { queryCopilot } from "@/lib/api";
import type { CopilotResponse } from "@/lib/types";

interface CopilotPanelProps {
  horizonDays: number;
  selectedQuantile: "q50" | "q80" | "q90";
}

const PRESET_SCENARIOS = [
  "What if 2 General Medicine doctors take leave on Friday and AQI crosses 350?",
  "Suppose heavy monsoon rainfall hits 85 mm for the next 3 days and fever spikes 40%",
  "What if 12 General Ward beds are closed for maintenance and 1 Pediatrics doctor is absent?",
];

export default function CopilotPanel({ horizonDays, selectedQuantile }: CopilotPanelProps) {
  const [query, setQuery] = useState(PRESET_SCENARIOS[0]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<CopilotResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async (textOverride?: string) => {
    const q = (textOverride ?? query).trim();
    if (!q) return;
    if (textOverride) setQuery(textOverride);
    setLoading(true);
    setError(null);
    try {
      const res = await queryCopilot({
        query: q,
        horizon_days: Math.min(horizonDays, 7),
        quantile: selectedQuantile,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to run Scenario Copilot");
    } finally {
      setLoading(false);
    }
  };

  const scenarioChartData = useMemo(() => {
    if (!result) return [];
    return result.capacity_before.days.map((bDay, idx) => {
      const aDay = result.capacity_after.days[idx] || bDay;
      return {
        label: `${bDay.date.slice(5)} (${bDay.day_name})`,
        waitBefore: bDay.summary.peak_dept_wait_minutes,
        waitAfter: aDay.summary.peak_dept_wait_minutes,
      };
    });
  }, [result]);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-600 text-white">
            <Bot className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Constraint-Aware Scenario Copilot
            </h2>
            <p className="text-xs text-slate-500">
              Translates natural-language what-if shocks into LightGBM + OR-Tools solver parameters
              and explains surges via TreeSHAP.
            </p>
          </div>
        </div>
        {result && (
          <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700">
            <SlidersHorizontal className="h-3 w-3" />
            {result.extraction_mode}
          </span>
        )}
      </div>

      {/* Preset Chips */}
      <div className="mb-3 flex flex-wrap gap-2">
        {PRESET_SCENARIOS.map((preset, idx) => (
          <button
            key={idx}
            onClick={() => handleRun(preset)}
            className="rounded-full border border-indigo-200 bg-indigo-50/70 px-3 py-1 text-left text-xs font-medium text-indigo-800 transition hover:bg-indigo-100"
          >
            {preset}
          </button>
        ))}
      </div>

      {/* Input Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleRun();
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a what-if constraint scenario (e.g., '2 GenMed doctors absent on Monday and AQI 360')..."
          className="flex-1 rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100"
        />
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
        >
          <Send className="h-4 w-4" />
          {loading ? "Solving..." : "Simulate"}
        </button>
      </form>

      {error && (
        <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700">
          {error}
        </div>
      )}

      {result && (
        <div className="mt-4 space-y-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
          {/* Extracted Constraints Pills */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-semibold text-slate-600">Parsed Solver Parameters:</span>
            {Object.entries(result.parsed_constraints.doctor_delta).map(([d, v]) => (
              <span
                key={d}
                className="rounded-md bg-rose-100 px-2 py-0.5 font-mono text-[11px] text-rose-800"
              >
                doctor_delta[{d}] = {v > 0 ? `+${v}` : v}
              </span>
            ))}
            {Object.entries(result.parsed_constraints.bed_delta).map(([w, v]) => (
              <span
                key={w}
                className="rounded-md bg-rose-100 px-2 py-0.5 font-mono text-[11px] text-rose-800"
              >
                bed_delta[{w}] = {v > 0 ? `+${v}` : v}
              </span>
            ))}
            {result.parsed_constraints.aqi_override !== null && (
              <span className="rounded-md bg-amber-100 px-2 py-0.5 font-mono text-[11px] text-amber-800">
                aqi_override = {result.parsed_constraints.aqi_override}
              </span>
            )}
            {result.parsed_constraints.rainfall_override !== null && (
              <span className="rounded-md bg-sky-100 px-2 py-0.5 font-mono text-[11px] text-sky-800">
                rainfall_mm = {result.parsed_constraints.rainfall_override}
              </span>
            )}
            {result.parsed_constraints.syndromic_multiplier !== 1 && (
              <span className="rounded-md bg-purple-100 px-2 py-0.5 font-mono text-[11px] text-purple-800">
                syndromic_shock = {result.parsed_constraints.syndromic_multiplier}x
              </span>
            )}
            <span className="rounded-md bg-slate-200 px-2 py-0.5 font-mono text-[11px] text-slate-700">
              target_days = {JSON.stringify(result.parsed_constraints.target_day_index)}
            </span>
          </div>

          {/* Grounded Explanation */}
          <div className="rounded-xl border border-indigo-100 bg-white p-3.5 text-xs leading-relaxed text-slate-700">
            <div className="mb-1 flex items-center gap-1.5 font-semibold text-indigo-700">
              <Sparkles className="h-3.5 w-3.5" />
              SHAP &amp; OR-Tools Operational Briefing
            </div>
            {result.explanation}
          </div>

          {/* Before / After KPI Comparison */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] text-slate-500">Peak OPD Wait</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                {result.capacity_before.kpis.peak_opd_wait_minutes}m →{" "}
                <span className="text-emerald-700">
                  {result.capacity_after.kpis.peak_opd_wait_minutes}m
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] text-slate-500">Unmet Bed-Days</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                {result.capacity_before.kpis.total_unmet_bed_days} →{" "}
                <span className="text-emerald-700">
                  {result.capacity_after.kpis.total_unmet_bed_days}
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] text-slate-500">Peak Bed Util</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                {result.capacity_before.kpis.peak_bed_utilization_pct}% →{" "}
                <span className="text-emerald-700">
                  {result.capacity_after.kpis.peak_bed_utilization_pct}%
                </span>
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] text-slate-500">MILP Mitigation Cost</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                ₹{result.milp_plan.total_estimated_cost_inr.toLocaleString("en-IN")} (
                {result.milp_plan.action_cards.length} actions)
              </div>
            </div>
          </div>

          {/* Scenario Wait Chart & SHAP Drivers */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-3.5">
              <div className="mb-2 text-xs font-semibold text-slate-800">
                Scenario Peak OPD Wait: Unmitigated vs. MILP Plan (min)
              </div>
              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={scenarioChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                    <YAxis unit="m" tick={{ fontSize: 10 }} />
                    <Tooltip
                      formatter={(v, name) => [
                        `${v} min`,
                        name === "waitBefore" ? "Unmitigated Shock" : "MILP Mitigated",
                      ]}
                    />
                    <Bar dataKey="waitBefore" fill="#fb7185" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="waitAfter" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-3.5">
              <div className="mb-2 text-xs font-semibold text-slate-800">
                Peak Day ({result.peak_day.date}) TreeSHAP Attribution &amp; Top Actions
              </div>
              <div className="space-y-2">
                {result.peak_day.shap_drivers.slice(0, 4).map((g) => (
                  <div key={g.driver}>
                    <div className="flex justify-between text-[11px]">
                      <span className="font-medium text-slate-700">{g.driver}</span>
                      <span className="font-semibold text-indigo-700">
                        {g.share_pct}% ({g.shap_visits >= 0 ? "+" : ""}
                        {g.shap_visits})
                      </span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-indigo-600"
                        style={{ width: `${Math.min(100, Math.max(5, g.share_pct))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              {result.milp_plan.action_cards.length > 0 && (
                <div className="mt-3 border-t border-slate-100 pt-2">
                  <div className="text-[11px] font-semibold text-slate-600">
                    Top Prescriptive Actions:
                  </div>
                  <ul className="mt-1 space-y-1 text-[11px] text-slate-700">
                    {result.milp_plan.action_cards.slice(0, 3).map((c) => (
                      <li key={c.card_id}>
                        • <span className="font-medium">{c.date}:</span> {c.title}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
