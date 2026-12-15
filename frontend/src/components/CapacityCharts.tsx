"use client";

import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CapacityHorizonResult, OverviewResponse } from "@/lib/types";

interface CapacityChartsProps {
  baseline: CapacityHorizonResult;
  mitigated: CapacityHorizonResult;
  metadata: OverviewResponse["metadata"];
}

export default function CapacityCharts({
  baseline,
  mitigated,
  metadata,
}: CapacityChartsProps) {
  const [selectedDept, setSelectedDept] = useState<string>("GenMed");
  const [selectedWard, setSelectedWard] = useState<string>("Fever_Isolation");

  const opdData = useMemo(() => {
    return baseline.days.map((bDay, idx) => {
      const mDay = mitigated.days[idx] || bDay;
      const bOpd = bDay.opd[selectedDept];
      const mOpd = mDay.opd[selectedDept];
      return {
        label: `${bDay.date.slice(5)} (${bDay.day_name})`,
        waitBefore: bOpd.avg_wait_minutes,
        waitAfter: mOpd.avg_wait_minutes,
        docsBefore: bOpd.doctors,
        docsAfter: mOpd.doctors,
        arrivals: bOpd.forecast_arrivals,
      };
    });
  }, [baseline, mitigated, selectedDept]);

  const wardData = useMemo(() => {
    return baseline.days.map((bDay, idx) => {
      const mDay = mitigated.days[idx] || bDay;
      const bWard = bDay.wards[selectedWard];
      const mWard = mDay.wards[selectedWard];
      return {
        label: `${bDay.date.slice(5)} (${bDay.day_name})`,
        demand: bWard.projected_bed_demand,
        capBefore: bWard.effective_beds,
        capAfter: mWard.effective_beds,
        admits: bWard.new_admissions,
        discharges: bWard.expected_discharges,
      };
    });
  }, [baseline, mitigated, selectedWard]);

  const targetWait = metadata.opd_capacity[selectedDept]?.target_wait_minutes ?? 22;

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
      {/* Left: Erlang-C OPD Wait Time */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Erlang-C (M/M/c) OPD Wait Time
              </h3>
              <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700">
                Queueing Theory
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Peak-hour doctor queueing wait before vs. after approved MILP OPD sessions.
            </p>
          </div>
          <div className="flex gap-1">
            {Object.entries(metadata.departments).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setSelectedDept(k)}
                className={`rounded-md px-2 py-1 text-xs font-medium ${
                  selectedDept === k
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {lbl.split(" ")[0]}
              </button>
            ))}
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={opdData} margin={{ top: 10, right: 12, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#64748b" }} />
              <YAxis unit="m" tick={{ fontSize: 11, fill: "#64748b" }} />
              <Tooltip
                contentStyle={{ borderRadius: "10px", fontSize: "12px" }}
                formatter={(v, name) => [
                  `${v} min`,
                  name === "waitBefore" ? "Static Staffing Wait" : "After Approved MILP Plan",
                ]}
              />
              <ReferenceLine
                y={targetWait}
                stroke="#f59e0b"
                strokeDasharray="4 4"
                label={{
                  value: `SLA Target (${targetWait}m)`,
                  position: "insideTopRight",
                  fill: "#b45309",
                  fontSize: 10,
                }}
              />
              <Bar dataKey="waitBefore" fill="#fb7185" radius={[4, 4, 0, 0]} name="waitBefore" />
              <Bar dataKey="waitAfter" fill="#10b981" radius={[4, 4, 0, 0]} name="waitAfter" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Right: Two-Stage LOS Bed-Flow */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Two-Stage LOS Inpatient Bed Demand
              </h3>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                Inflow − Discharge + LOS
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Multi-day ward cohort balance showing lagged bed surges vs. flexed bed capacity.
            </p>
          </div>
          <div className="flex flex-wrap gap-1">
            {Object.entries(metadata.wards).map(([k, w]) => (
              <button
                key={k}
                onClick={() => setSelectedWard(k)}
                className={`rounded-md px-2 py-1 text-xs font-medium ${
                  selectedWard === k
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {k.replace("_", " ")}
              </button>
            ))}
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={wardData} margin={{ top: 10, right: 12, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#64748b" }} />
              <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
              <Tooltip
                contentStyle={{ borderRadius: "10px", fontSize: "12px" }}
                formatter={(v, name) => {
                  const labels: Record<string, string> = {
                    demand: "Projected Bed Demand",
                    capBefore: "Baseline Ward Beds",
                    capAfter: "Effective Beds (After Flex/Nurses)",
                  };
                  return [`${v} beds`, labels[String(name)] ?? String(name)];
                }}
              />
              <Bar dataKey="demand" fill="#6366f1" fillOpacity={0.8} radius={[4, 4, 0, 0]} name="demand" />
              <Line
                type="stepAfter"
                dataKey="capBefore"
                stroke="#f43f5e"
                strokeWidth={2}
                strokeDasharray="4 4"
                dot={false}
                name="capBefore"
              />
              <Line
                type="stepAfter"
                dataKey="capAfter"
                stroke="#059669"
                strokeWidth={2.4}
                dot={{ r: 2 }}
                name="capAfter"
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
