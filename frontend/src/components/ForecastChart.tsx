"use client";

import React, { useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ForecastDay, HistoricalDay, OverviewResponse } from "@/lib/types";

interface ForecastChartProps {
  historical: HistoricalDay[];
  forecastDays: ForecastDay[];
  metadata: OverviewResponse["metadata"];
  selectedQuantile: "q50" | "q80" | "q90";
}

export default function ForecastChart({
  historical,
  forecastDays,
  metadata,
  selectedQuantile,
}: ForecastChartProps) {
  const [selectedSeries, setSelectedSeries] = useState<string>("Total");

  const seriesOptions = useMemo(() => {
    const opts: Array<{ id: string; label: string; level: string }> = [
      { id: "Total", label: "Total Hospital", level: "Root" },
    ];
    for (const [deptKey, deptLabel] of Object.entries(metadata.departments)) {
      opts.push({ id: deptKey, label: deptLabel, level: "Dept" });
    }
    for (const [ailKey, prof] of Object.entries(metadata.ailment_profiles)) {
      opts.push({ id: ailKey, label: prof.label, level: "Ailment" });
    }
    return opts;
  }, [metadata]);

  const chartData = useMemo(() => {
    const histTail = historical.slice(-14).map((h) => ({
      date: h.date.slice(5),
      fullDate: h.date,
      actual: Number((h as unknown as Record<string, number>)[selectedSeries] ?? 0),
      q50: null as number | null,
      q90: null as number | null,
      bandRange: null as [number, number] | null,
      aqi: h.aqi,
      rain: h.rainfall_mm,
      phase: "Observed",
    }));

    const fcRows = forecastDays.map((d) => {
      const s = d.series[selectedSeries] || d.series["Total"];
      return {
        date: `${d.date.slice(5)} (${d.day_name})`,
        fullDate: d.date,
        actual: null as number | null,
        q50: s.q50,
        q90: s.q90,
        q80: s.q80,
        bandRange: [s.q10, s.q90] as [number, number],
        aqi: d.exogenous.aqi,
        rain: d.exogenous.rainfall_mm,
        phase: "Forecast",
      };
    });

    return [...histTail, ...fcRows];
  }, [historical, forecastDays, selectedSeries]);

  const activeAilmentProfile = metadata.ailment_profiles[selectedSeries];

  // Approximate daily baseline OPD capacity line when viewing Total or Department
  const capacityReference = useMemo(() => {
    if (selectedSeries === "Total") {
      return Object.values(metadata.opd_capacity).reduce(
        (acc, c) => acc + c.baseline_doctors * (360 / c.mean_consult_minutes),
        0
      );
    }
    if (metadata.opd_capacity[selectedSeries]) {
      const c = metadata.opd_capacity[selectedSeries];
      return Math.round(c.baseline_doctors * (360 / c.mean_consult_minutes));
    }
    return null;
  }, [metadata, selectedSeries]);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Hierarchical Demand Forecast &amp; Conformal Surge Bounds
            </h2>
            <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700">
              MinT-Reconciled + CQR
            </span>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Coherent bottom-up reconciliation across Total Hospital → Department → IDSP Ailment Cluster.
            {activeAilmentProfile && (
              <span className="ml-1 font-medium text-slate-700">
                [{activeAilmentProfile.idsp_syndrome} · P(Admit)={(activeAilmentProfile.p_admit * 100).toFixed(0)}% · Mean LOS {activeAilmentProfile.mean_los_days}d]
              </span>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {seriesOptions.map((opt) => {
            const active = selectedSeries === opt.id;
            return (
              <button
                key={opt.id}
                onClick={() => setSelectedSeries(opt.id)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? "bg-slate-900 text-white shadow-xs"
                    : opt.level === "Root"
                    ? "bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
                    : opt.level === "Dept"
                    ? "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    : "border border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              dataKey="date"
              tick={{ fontSize: 11, fill: "#64748b" }}
              interval="preserveStartEnd"
              minTickGap={22}
            />
            <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
            <Tooltip
              contentStyle={{
                borderRadius: "12px",
                borderColor: "#cbd5e1",
                fontSize: "12px",
              }}
              formatter={(value, name) => {
                if (Array.isArray(value)) {
                  return [`${value[0]} – ${value[1]} visits`, "CQR 10th–90th Band"];
                }
                const labelMap: Record<string, string> = {
                  actual: "Observed Visits",
                  q50: "Median Forecast (q50)",
                  q90: "Surge Upper Bound (q90)",
                  q80: "80th Quantile (q80)",
                };
                return [`${value} visits`, labelMap[String(name)] ?? String(name)];
              }}
            />
            <Area
              type="monotone"
              dataKey="bandRange"
              stroke="none"
              fill="#6366f1"
              fillOpacity={0.14}
              name="bandRange"
            />
            <Line
              type="monotone"
              dataKey="actual"
              stroke="#0f172a"
              strokeWidth={2.2}
              dot={{ r: 2.5 }}
              connectNulls={false}
              name="actual"
            />
            <Line
              type="monotone"
              dataKey="q50"
              stroke="#4f46e5"
              strokeWidth={2.2}
              dot={{ r: 2.5 }}
              name="q50"
            />
            <Line
              type="monotone"
              dataKey={selectedQuantile === "q80" ? "q80" : "q90"}
              stroke="#e11d48"
              strokeWidth={1.8}
              strokeDasharray="5 4"
              dot={false}
              name={selectedQuantile === "q80" ? "q80" : "q90"}
            />
            {capacityReference && (
              <ReferenceLine
                y={capacityReference}
                stroke="#d97706"
                strokeDasharray="4 4"
                label={{
                  value: `Baseline OPD Shift Cap (~${Math.round(capacityReference)})`,
                  position: "insideTopRight",
                  fill: "#b45309",
                  fontSize: 11,
                }}
              />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
