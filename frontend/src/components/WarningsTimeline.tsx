"use client";

import React, { useMemo } from "react";
import { AlertTriangle, CheckCircle2, Flame } from "lucide-react";
import type { CapacityHorizonResult, OverviewResponse } from "@/lib/types";

interface WarningsTimelineProps {
  baseline: CapacityHorizonResult;
  mitigated: CapacityHorizonResult;
  metadata: OverviewResponse["metadata"];
}

export default function WarningsTimeline({
  baseline,
  mitigated,
  metadata,
}: WarningsTimelineProps) {
  const activeWarningKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const w of mitigated.warnings) {
      keys.add(`${w.date}|${w.type}|${w.resource}`);
    }
    return keys;
  }, [mitigated.warnings]);

  // Aggregate expected inpatient admissions over the horizon by ailment
  const ailmentAdmits = useMemo(() => {
    const totals: Record<string, number> = {};
    for (const d of baseline.days) {
      for (const [ail, cnt] of Object.entries(d.ailment_admissions || {})) {
        totals[ail] = (totals[ail] || 0) + cnt;
      }
    }
    const maxVal = Math.max(...Object.values(totals), 1);
    return Object.entries(totals)
      .map(([ail, total]) => ({
        ailment: ail,
        label: metadata.ailment_profiles[ail]?.label ?? ail,
        ward: metadata.ailment_profiles[ail]?.primary_ward ?? "",
        los: metadata.ailment_profiles[ail]?.mean_los_days ?? 3,
        total: Math.round(total * 10) / 10,
        pct: Math.round((total / maxVal) * 100),
      }))
      .sort((a, b) => b.total - a.total);
  }, [baseline.days, metadata.ailment_profiles]);

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
      {/* Early Shortage Warning Feed */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-2">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-amber-600" />
            <h2 className="text-base font-semibold text-slate-900">
              Early Shortage Warnings &amp; Resolution Status
            </h2>
          </div>
          <span className="text-xs font-medium text-slate-500">
            {mitigated.warnings.length} active / {baseline.warnings.length} baseline
          </span>
        </div>

        {baseline.warnings.length === 0 ? (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 text-xs text-emerald-800">
            No capacity warnings triggered across this horizon.
          </div>
        ) : (
          <div className="grid max-h-56 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2">
            {baseline.warnings.slice(0, 14).map((w, idx) => {
              const key = `${w.date}|${w.type}|${w.resource}`;
              const stillActive = activeWarningKeys.has(key);
              return (
                <div
                  key={`${key}-${idx}`}
                  className={`flex items-start justify-between gap-2 rounded-xl border p-2.5 text-xs ${
                    stillActive
                      ? w.severity === "CRITICAL"
                        ? "border-rose-200 bg-rose-50/60"
                        : "border-amber-200 bg-amber-50/60"
                      : "border-emerald-200 bg-emerald-50/50"
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                      <span>{w.date}</span>
                      <span className="text-slate-400">·</span>
                      <span>{w.resource.replace("_", " ")}</span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-600">{w.metric}</div>
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold ${
                      stillActive
                        ? w.severity === "CRITICAL"
                          ? "bg-rose-600 text-white"
                          : "bg-amber-500 text-white"
                        : "bg-emerald-600 text-white"
                    }`}
                  >
                    {stillActive ? (
                      w.severity
                    ) : (
                      <>
                        <CheckCircle2 className="h-3 w-3" /> CLEARED
                      </>
                    )}
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Ailment Inpatient Admission Drivers */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <Flame className="h-4 w-4 text-rose-500" />
          <h2 className="text-base font-semibold text-slate-900">
            Inpatient Admissions by Ailment
          </h2>
        </div>
        <p className="mb-3 text-xs text-slate-500">
          Projected horizon admissions driving multi-day LOS bed occupancy.
        </p>

        <div className="space-y-2.5">
          {ailmentAdmits.map((item) => (
            <div key={item.ailment}>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="font-medium text-slate-800">{item.label}</span>
                <span className="font-semibold text-slate-700">
                  {item.total} pts · {item.los}d LOS
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full bg-indigo-600"
                  style={{ width: `${Math.max(8, item.pct)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
