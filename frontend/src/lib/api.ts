import type {
  CapacityConfig,
  CapacityHorizonResult,
  CopilotResponse,
  EvaluationResponse,
  OverviewResponse,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchOverview(
  horizon = 14,
  quantile: "q50" | "q80" | "q90" = "q90"
): Promise<OverviewResponse> {
  const res = await fetch(`${API_BASE}/api/overview?horizon=${horizon}&quantile=${quantile}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Overview API failed: ${res.status}`);
  return res.json();
}

export async function simulatePlan(params: {
  horizon_days: number;
  quantile: "q50" | "q80" | "q90";
  approved_card_ids: string[];
}): Promise<{
  approved_count: number;
  approved_cost_inr: number;
  capacity_approved: CapacityHorizonResult;
}> {
  const res = await fetch(`${API_BASE}/api/plan/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(`Simulate API failed: ${res.status}`);
  return res.json();
}

export async function queryCopilot(params: {
  query: string;
  horizon_days: number;
  quantile: "q50" | "q80" | "q90";
}): Promise<CopilotResponse> {
  const res = await fetch(`${API_BASE}/api/copilot/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(`Copilot API failed: ${res.status}`);
  return res.json();
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch(`${API_BASE}/api/evaluation`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Evaluation API failed: ${res.status}`);
  return res.json();
}

export async function updateCapacityConfig(config: CapacityConfig): Promise<void> {
  const res = await fetch(`${API_BASE}/api/config/capacity`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  if (!res.ok) throw new Error(`Capacity update failed: ${res.status}`);
}

export async function updateCityProfile(cityKey: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/config/city`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ city_key: cityKey }),
  });
  if (!res.ok) throw new Error(`City switch failed: ${res.status}`);
}

export async function uploadAggregateCsv(csvText: string, datasetLabel?: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/data/upload-csv`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv_text: csvText, dataset_label: datasetLabel }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `Upload failed (${res.status})` }));
    throw new Error(err.detail || `Upload failed (${res.status})`);
  }
}

export async function resetToReferenceData(): Promise<void> {
  const res = await fetch(`${API_BASE}/api/data/reset`, { method: "POST" });
  if (!res.ok) throw new Error(`Reset failed: ${res.status}`);
}
