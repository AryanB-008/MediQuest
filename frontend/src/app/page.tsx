"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bot,
  Calendar,
  Clock,
  Hospital,
  RefreshCw,
  Settings2,
  ShieldAlert,
} from "lucide-react";
import ApprovalCardsPanel from "@/components/ApprovalCardsPanel";
import CapacityCharts from "@/components/CapacityCharts";
import CopilotPanel from "@/components/CopilotPanel";
import EvaluationPanel from "@/components/EvaluationPanel";
import ForecastChart from "@/components/ForecastChart";
import HospitalConfigModal from "@/components/HospitalConfigModal";
import WarningsTimeline from "@/components/WarningsTimeline";
import { fetchEvaluation, fetchOverview, simulatePlan } from "@/lib/api";
import type {
  CapacityHorizonResult,
  EvaluationResponse,
  OverviewResponse,
} from "@/lib/types";

type TabId = "operations" | "copilot" | "evaluation";

export default function CareFlowDashboard() {
  const [horizon, setHorizon] = useState<number>(7);
  const [quantile, setQuantile] = useState<"q50" | "q80" | "q90">("q90");
  const [activeTab, setActiveTab] = useState<TabId>("operations");

  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [approvedIds, setApprovedIds] = useState<string[]>([]);
  const [approvedCapacity, setApprovedCapacity] = useState<CapacityHorizonResult | null>(null);
  const [approvedCostInr, setApprovedCostInr] = useState<number>(0);

  const [loading, setLoading] = useState<boolean>(true);
  const [simulating, setSimulating] = useState<boolean>(false);
  const [configOpen, setConfigOpen] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ov, ev] = await Promise.all([
        fetchOverview(horizon, quantile),
        fetchEvaluation(),
      ]);
      setOverview(ov);
      setEvaluation(ev);
      setApprovedIds([]);
      setApprovedCapacity(ov.capacity_baseline);
      setApprovedCostInr(0);
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Unable to connect to CareFlow FastAPI backend at http://localhost:8000"
      );
    } finally {
      setLoading(false);
    }
  }, [horizon, quantile]);

  useEffect(() => {
    let active = true;
    Promise.all([fetchOverview(horizon, quantile), fetchEvaluation()])
      .then(([ov, ev]) => {
        if (!active) return;
        setOverview(ov);
        setEvaluation(ev);
        setApprovedIds([]);
        setApprovedCapacity(ov.capacity_baseline);
        setApprovedCostInr(0);
        setError(null);
      })
      .catch((e) => {
        if (!active) return;
        setError(
          e instanceof Error
            ? e.message
            : "Unable to connect to CareFlow FastAPI backend at http://localhost:8000"
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [horizon, quantile]);

  const runSimulation = useCallback(
    async (nextIds: string[]) => {
      if (!overview) return;
      setApprovedIds(nextIds);
      if (nextIds.length === 0) {
        setApprovedCapacity(overview.capacity_baseline);
        setApprovedCostInr(0);
        return;
      }
      setSimulating(true);
      try {
        const res = await simulatePlan({
          horizon_days: horizon,
          quantile,
          approved_card_ids: nextIds,
        });
        setApprovedCapacity(res.capacity_approved);
        setApprovedCostInr(res.approved_cost_inr);
      } catch (e) {
        console.error(e);
      } finally {
        setSimulating(false);
      }
    },
    [overview, horizon, quantile]
  );

  const handleToggleCard = (cardId: string) => {
    const exists = approvedIds.includes(cardId);
    const nextIds = exists
      ? approvedIds.filter((id) => id !== cardId)
      : [...approvedIds, cardId];
    runSimulation(nextIds);
  };

  const handleApproveAll = () => {
    if (!overview) return;
    const allIds = overview.milp_plan.action_cards.map((c) => c.card_id);
    setApprovedIds(allIds);
    setApprovedCapacity(overview.capacity_mitigated);
    setApprovedCostInr(overview.milp_plan.total_estimated_cost_inr);
  };

  const handleClearAll = () => {
    if (!overview) return;
    setApprovedIds([]);
    setApprovedCapacity(overview.capacity_baseline);
    setApprovedCostInr(0);
  };

  const peakShapInfo = useMemo(() => {
    if (!overview) return { date: "", drivers: [] };
    const days = overview.forecast.days;
    const peak = days.reduce((best, cur) =>
      cur.series.Total[quantile] > best.series.Total[quantile] ? cur : best
    );
    return {
      date: `${peak.date} (${peak.day_name})`,
      drivers: peak.shap_drivers_total.driver_groups,
    };
  }, [overview, quantile]);

  const activeCap = approvedCapacity ?? overview?.capacity_baseline ?? null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-white shadow-xs">
              <Hospital className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-slate-900">CareFlow</h1>
                <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                  MediQuest AI 2027 · Operational Decision Support
                </span>
              </div>
              <p className="text-xs text-slate-500">
                {overview
                  ? `${overview.metadata.dataset_mode ?? overview.metadata.hospital.name} · Origin ${overview.forecast.origin_date} · ${overview.forecast.weather_source ?? "Open-Meteo"}`
                  : "Prescriptive Hospital Demand & Capacity Intelligence"}
              </p>
            </div>
          </div>

          {/* Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="inline-flex items-center rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
              <Calendar className="ml-1.5 mr-1 h-3.5 w-3.5 text-slate-500" />
              {[7, 14].map((h) => (
                <button
                  key={h}
                  onClick={() => setHorizon(h)}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    horizon === h ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
                  }`}
                >
                  {h}d Horizon
                </button>
              ))}
            </div>

            <div className="inline-flex items-center rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
              {(
                [
                  { k: "q50", lbl: "q50 Expected" },
                  { k: "q80", lbl: "q80 High" },
                  { k: "q90", lbl: "q90 Surge Risk" },
                ] as const
              ).map((item) => (
                <button
                  key={item.k}
                  onClick={() => setQuantile(item.k)}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    quantile === item.k
                      ? item.k === "q90"
                        ? "bg-rose-600 text-white shadow-xs"
                        : "bg-slate-900 text-white shadow-xs"
                      : "text-slate-600"
                  }`}
                >
                  {item.lbl}
                </button>
              ))}
            </div>

            <button
              onClick={() => setConfigOpen(true)}
              disabled={!overview}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
            >
              <Settings2 className="h-3.5 w-3.5" />
              Hospital Setup / CSV
            </button>

            <button
              onClick={loadData}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* Sub-navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-1 px-4 sm:px-6">
          {(
            [
              { id: "operations", label: "Operations & MILP Optimizer", icon: Activity },
              { id: "copilot", label: "What-If Scenario Copilot", icon: Bot },
              { id: "evaluation", label: "Benchmarks, Backtest & Data", icon: BarChart3 },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 border-b-2 px-3.5 py-2.5 text-xs font-semibold transition ${
                  active
                    ? "border-indigo-600 text-indigo-700"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl space-y-5 px-4 py-6 sm:px-6">
        {error && (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
            <strong>Connection Error:</strong> {error}. Ensure the FastAPI backend is running on{" "}
            <code>http://localhost:8000</code>.
          </div>
        )}

        {loading && !overview ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="h-28 animate-pulse rounded-2xl bg-slate-200" />
            ))}
          </div>
        ) : (
          overview &&
          activeCap && (
            <>
              {/* Executive KPI Strip */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                    <span>Peak Erlang-C OPD Wait</span>
                    <Clock className="h-4 w-4 text-amber-500" />
                  </div>
                  <div className="mt-2 flex items-baseline gap-2">
                    <span className="text-2xl font-bold text-slate-900">
                      {activeCap.kpis.peak_opd_wait_minutes} min
                    </span>
                    {approvedIds.length > 0 && (
                      <span className="text-xs font-medium text-emerald-700">
                        (was {overview.capacity_baseline.kpis.peak_opd_wait_minutes}m)
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Computed from {quantile.toUpperCase()} arrival rate &amp; doctor count
                  </p>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                    <span>Peak Ward Bed Utilization</span>
                    <Activity className="h-4 w-4 text-indigo-600" />
                  </div>
                  <div className="mt-2 flex items-baseline gap-2">
                    <span className="text-2xl font-bold text-slate-900">
                      {activeCap.kpis.peak_bed_utilization_pct}%
                    </span>
                    {approvedIds.length > 0 && (
                      <span className="text-xs font-medium text-emerald-700">
                        (was {overview.capacity_baseline.kpis.peak_bed_utilization_pct}%)
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Two-stage LOS cohort inflow minus expected discharges
                  </p>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                    <span>Projected Unmet Bed-Days</span>
                    <ShieldAlert className="h-4 w-4 text-rose-500" />
                  </div>
                  <div className="mt-2 flex items-baseline gap-2">
                    <span
                      className={`text-2xl font-bold ${
                        activeCap.kpis.total_unmet_bed_days > 0
                          ? "text-rose-600"
                          : "text-emerald-700"
                      }`}
                    >
                      {activeCap.kpis.total_unmet_bed_days}
                    </span>
                    {approvedIds.length > 0 && (
                      <span className="text-xs text-slate-400">
                        (baseline {overview.capacity_baseline.kpis.total_unmet_bed_days})
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    {approvedIds.length}/{overview.milp_plan.action_cards.length} MILP actions
                    approved
                  </p>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                    <span>Active Surge Warnings</span>
                    <AlertTriangle className="h-4 w-4 text-amber-600" />
                  </div>
                  <div className="mt-2 flex items-baseline gap-2">
                    <span className="text-2xl font-bold text-slate-900">
                      {activeCap.kpis.critical_alert_count}{" "}
                      <span className="text-sm font-medium text-rose-600">critical</span>
                    </span>
                    <span className="text-xs text-slate-500">
                      / {activeCap.kpis.total_warning_count} total
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Early alerts trigger on {quantile.toUpperCase()} surge envelope
                  </p>
                </div>
              </div>

              {/* Tab Views */}
              {activeTab === "operations" && (
                <div className="space-y-5">
                  <ForecastChart
                    historical={overview.historical_tail}
                    forecastDays={overview.forecast.days}
                    metadata={overview.metadata}
                    selectedQuantile={quantile}
                  />

                  <CapacityCharts
                    baseline={overview.capacity_baseline}
                    mitigated={activeCap}
                    metadata={overview.metadata}
                  />

                  <ApprovalCardsPanel
                    cards={overview.milp_plan.action_cards}
                    approvedIds={approvedIds}
                    onToggleCard={handleToggleCard}
                    onApproveAll={handleApproveAll}
                    onClearAll={handleClearAll}
                    baselineKpis={overview.capacity_baseline.kpis}
                    approvedKpis={activeCap.kpis}
                    approvedCostInr={approvedCostInr}
                    shapDrivers={peakShapInfo.drivers}
                    peakForecastDate={peakShapInfo.date}
                    isSimulating={simulating}
                  />

                  <WarningsTimeline
                    baseline={overview.capacity_baseline}
                    mitigated={activeCap}
                    metadata={overview.metadata}
                  />
                </div>
              )}

              {activeTab === "copilot" && (
                <CopilotPanel horizonDays={horizon} selectedQuantile={quantile} />
              )}

              {activeTab === "evaluation" && evaluation && (
                <EvaluationPanel evaluation={evaluation} />
              )}

              {configOpen && (
                <HospitalConfigModal
                  open={configOpen}
                  onClose={() => setConfigOpen(false)}
                  metadata={overview.metadata}
                  onApplied={loadData}
                />
              )}
            </>
          )
        )}
      </main>
    </div>
  );
}
