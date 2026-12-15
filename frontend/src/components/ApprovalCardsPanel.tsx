"use client";

import React from "react";
import {
  BedDouble,
  CheckCircle2,
  Circle,
  Cpu,
  Download,
  Stethoscope,
  Users,
  Sparkles,
} from "lucide-react";
import type { ActionCard, CapacityKPIs, ShapDriverGroup } from "@/lib/types";

interface ApprovalCardsPanelProps {
  cards: ActionCard[];
  approvedIds: string[];
  onToggleCard: (cardId: string) => void;
  onApproveAll: () => void;
  onClearAll: () => void;
  baselineKpis: CapacityKPIs;
  approvedKpis: CapacityKPIs;
  approvedCostInr: number;
  shapDrivers: ShapDriverGroup[];
  peakForecastDate: string;
  isSimulating: boolean;
}

export default function ApprovalCardsPanel({
  cards,
  approvedIds,
  onToggleCard,
  onApproveAll,
  onClearAll,
  baselineKpis,
  approvedKpis,
  approvedCostInr,
  shapDrivers,
  peakForecastDate,
  isSimulating,
}: ApprovalCardsPanelProps) {
  const approvedSet = new Set(approvedIds);

  const badgeForCategory = (cat: ActionCard["category"]) => {
    if (cat === "OPD_SESSION") {
      return {
        label: "OPD Session",
        cls: "bg-indigo-50 text-indigo-700 border-indigo-200",
        icon: <Stethoscope className="h-3.5 w-3.5" />,
      };
    }
    if (cat === "BED_CONVERSION") {
      return {
        label: "Bed Conversion",
        cls: "bg-amber-50 text-amber-700 border-amber-200",
        icon: <BedDouble className="h-3.5 w-3.5" />,
      };
    }
    return {
      label: "Float Nurse",
      cls: "bg-emerald-50 text-emerald-700 border-emerald-200",
      icon: <Users className="h-3.5 w-3.5" />,
    };
  };

  const handleExportPlan = () => {
    const selectedCards = cards.filter((c) => approvedSet.has(c.card_id));
    const brief = {
      generated_at: new Date().toISOString(),
      peak_forecast_date: peakForecastDate,
      approved_actions_count: selectedCards.length,
      approved_estimated_cost_inr: approvedCostInr,
      kpi_impact: {
        baseline: baselineKpis,
        after_approval: approvedKpis,
      },
      shap_root_cause_drivers: shapDrivers,
      approved_action_cards: selectedCards,
    };
    const blob = new Blob([JSON.stringify(brief, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `careflow-approved-plan-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
      {/* Prescriptive MILP Action Cards (2 cols) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm xl:col-span-2">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">
                OR-Tools MILP Prescriptive Approval Queue
              </h2>
              {isSimulating && (
                <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] text-indigo-600">
                  Recalculating...
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Mathematically optimal shift, float-nurse, and bed-flex actions. Toggle cards to
              simulate human-in-the-loop approval impact.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={onApproveAll}
              className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-emerald-700"
            >
              Approve Optimal Plan ({cards.length})
            </button>
            <button
              onClick={onClearAll}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              Reset Static
            </button>
            <button
              onClick={handleExportPlan}
              disabled={approvedIds.length === 0}
              className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100 disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" />
              Export Brief
            </button>
          </div>
        </div>

        {/* Impact Strip */}
        <div className="mb-4 grid grid-cols-2 gap-3 rounded-xl border border-slate-100 bg-slate-50 p-3 sm:grid-cols-4">
          <div>
            <div className="text-[11px] font-medium text-slate-500">Peak OPD Wait</div>
            <div className="mt-0.5 flex items-baseline gap-1.5">
              <span className="text-sm font-bold text-slate-900">
                {approvedKpis.peak_opd_wait_minutes}m
              </span>
              <span className="text-xs text-slate-400 line-through">
                {baselineKpis.peak_opd_wait_minutes}m
              </span>
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500">Peak Bed Utilization</div>
            <div className="mt-0.5 flex items-baseline gap-1.5">
              <span className="text-sm font-bold text-slate-900">
                {approvedKpis.peak_bed_utilization_pct}%
              </span>
              <span className="text-xs text-slate-400 line-through">
                {baselineKpis.peak_bed_utilization_pct}%
              </span>
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500">Unmet Bed-Days</div>
            <div className="mt-0.5 flex items-baseline gap-1.5">
              <span className="text-sm font-bold text-emerald-700">
                {approvedKpis.total_unmet_bed_days}
              </span>
              <span className="text-xs text-rose-500">
                (was {baselineKpis.total_unmet_bed_days})
              </span>
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500">Approved Plan Cost</div>
            <div className="mt-0.5 text-sm font-bold text-slate-900">
              ₹{approvedCostInr.toLocaleString("en-IN")}
            </div>
          </div>
        </div>

        {cards.length === 0 ? (
          <div className="rounded-xl border border-dashed border-emerald-200 bg-emerald-50/50 p-6 text-center text-xs text-emerald-800">
            Baseline hospital staffing &amp; bed allocation satisfies all demand thresholds with zero
            MILP interventions needed.
          </div>
        ) : (
          <div className="grid max-h-80 grid-cols-1 gap-2.5 overflow-y-auto pr-1 md:grid-cols-2">
            {cards.map((card) => {
              const isApproved = approvedSet.has(card.card_id);
              const badge = badgeForCategory(card.category);
              const handleExportPlan = () => {
    const selectedCards = cards.filter((c) => approvedSet.has(c.card_id));
    const brief = {
      generated_at: new Date().toISOString(),
      peak_forecast_date: peakForecastDate,
      approved_actions_count: selectedCards.length,
      approved_estimated_cost_inr: approvedCostInr,
      kpi_impact: {
        baseline: baselineKpis,
        after_approval: approvedKpis,
      },
      shap_root_cause_drivers: shapDrivers,
      approved_action_cards: selectedCards,
    };
    const blob = new Blob([JSON.stringify(brief, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `careflow-approved-plan-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
                <button
                  key={card.card_id}
                  onClick={() => onToggleCard(card.card_id)}
                  className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition ${
                    isApproved
                      ? "border-emerald-300 bg-emerald-50/50 shadow-xs"
                      : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/60"
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium ${badge.cls}`}
                      >
                        {badge.icon}
                        {badge.label}
                      </span>
                      <span className="flex items-center gap-1 text-[11px] font-semibold text-slate-500">
                        {card.date}
                        {isApproved ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                        ) : (
                          <Circle className="h-4 w-4 text-slate-300" />
                        )}
                      </span>
                    </div>
                    <div className="mt-2 text-xs font-semibold text-slate-900">{card.title}</div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{card.detail}</p>
                  </div>
                  <div className="mt-2.5 flex items-center justify-between border-t border-slate-100 pt-2 text-[11px]">
                    <span className="font-medium text-slate-500">
                      Est. Cost: ₹{card.cost_inr.toLocaleString("en-IN")}
                    </span>
                    <span
                      className={`font-semibold ${
                        isApproved ? "text-emerald-700" : "text-indigo-600"
                      }`}
                    >
                      {isApproved ? "Approved" : "Click to Approve"}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* SHAP TreeSHAP Root-Cause Attribution */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-indigo-600" />
          <h2 className="text-base font-semibold text-slate-900">
            SHAP Forecast Attribution
          </h2>
        </div>
        <p className="mb-4 text-xs text-slate-500">
          Actual LightGBM TreeSHAP feature contributions explaining projected peak demand on{" "}
          <span className="font-semibold text-slate-700">{peakForecastDate}</span>.
        </p>

        <div className="space-y-3.5">
          {shapDrivers.map((drv) => {
            const positive = drv.shap_visits >= 0;
            const handleExportPlan = () => {
    const selectedCards = cards.filter((c) => approvedSet.has(c.card_id));
    const brief = {
      generated_at: new Date().toISOString(),
      peak_forecast_date: peakForecastDate,
      approved_actions_count: selectedCards.length,
      approved_estimated_cost_inr: approvedCostInr,
      kpi_impact: {
        baseline: baselineKpis,
        after_approval: approvedKpis,
      },
      shap_root_cause_drivers: shapDrivers,
      approved_action_cards: selectedCards,
    };
    const blob = new Blob([JSON.stringify(brief, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `careflow-approved-plan-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
              <div key={drv.driver}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800">{drv.driver}</span>
                  <span
                    className={`font-semibold ${
                      positive ? "text-rose-600" : "text-emerald-700"
                    }`}
                  >
                    {drv.share_pct}% ({positive ? "+" : ""}
                    {drv.shap_visits} visits)
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full rounded-full ${
                      positive ? "bg-indigo-600" : "bg-emerald-500"
                    }`}
                    style={{ width: `${Math.min(100, Math.max(4, drv.share_pct))}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-5 rounded-xl border border-slate-100 bg-slate-50 p-3 text-[11px] leading-relaxed text-slate-600">
          <span className="font-semibold text-slate-800">Human-in-the-Loop Guarantee:</span>{" "}
          CareFlow strictly performs operational demand &amp; resource optimization. It never outputs
          clinical diagnosis, patient triage, or treatment recommendations.
        </div>
      </div>
    </div>
  );
}
