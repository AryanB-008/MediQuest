"use client";

import React, { useState } from "react";
import { Download, Globe, RotateCcw, Settings2, ShieldCheck, Upload, X } from "lucide-react";
import {
  API_BASE,
  resetToReferenceData,
  updateCapacityConfig,
  updateCityProfile,
  uploadAggregateCsv,
} from "@/lib/api";
import type { CapacityConfig, OverviewResponse } from "@/lib/types";

interface HospitalConfigModalProps {
  open: boolean;
  onClose: () => void;
  metadata: OverviewResponse["metadata"];
  onApplied: () => void;
}

export default function HospitalConfigModal({
  open,
  onClose,
  metadata,
  onApplied,
}: HospitalConfigModalProps) {
  const [doctors, setDoctors] = useState<Record<string, number>>(
    () => ({ ...(metadata.capacity_config?.doctors ?? {}) })
  );
  const [wardBeds, setWardBeds] = useState<Record<string, number>>(
    () => ({ ...(metadata.capacity_config?.ward_beds ?? {}) })
  );
  const [floatPool, setFloatPool] = useState<number>(
    () => metadata.capacity_config?.float_nurses_pool ?? 8
  );
  const [cityKey, setCityKey] = useState<string>(() => metadata.city_key ?? "lucknow");
  const [saving, setSaving] = useState(false);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvSuccess, setCsvSuccess] = useState<string | null>(null);

  if (!open) return null;

  const handleSaveCapacity = async () => {
    setSaving(true);
    setCsvError(null);
    try {
      const cfg: CapacityConfig = {
        doctors,
        ward_beds: wardBeds,
        float_nurses_pool: floatPool,
      };
      await updateCapacityConfig(cfg);
      if (cityKey && cityKey !== metadata.city_key) {
        await updateCityProfile(cityKey);
      }
      onApplied();
      onClose();
    } catch (e) {
      setCsvError(e instanceof Error ? e.message : "Failed to save capacity settings");
    } finally {
      setSaving(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    setCsvSuccess(null);
    setSaving(true);
    try {
      const text = await file.text();
      await uploadAggregateCsv(text, `Uploaded CSV: ${file.name}`);
      setCsvSuccess(`Ingested "${file.name}" with zero-PII verification.`);
      onApplied();
    } catch (err) {
      setCsvError(err instanceof Error ? err.message : "CSV validation failed");
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    setCsvError(null);
    setCsvSuccess(null);
    try {
      await resetToReferenceData();
      onApplied();
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs">
      <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="mb-4 flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <Settings2 className="h-5 w-5 text-indigo-600" />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Hospital Capacity Configuration &amp; Aggregate CSV Import
              </h2>
              <p className="text-xs text-slate-500">
                Active dataset: <span className="font-medium text-slate-700">{metadata.dataset_mode}</span>
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Section 1: City Weather Profile + Doctor & Bed Configuration */}
        <div className="space-y-4">
          {metadata.available_cities && (
            <div>
              <h3 className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                <Globe className="h-3.5 w-3.5 text-indigo-600" />
                Live Open-Meteo Regional Weather &amp; AQI Feed
              </h3>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {Object.entries(metadata.available_cities).map(([ck, label]) => (
                  <button
                    key={ck}
                    type="button"
                    onClick={() => setCityKey(ck)}
                    className={`rounded-xl border px-3 py-2 text-left text-xs font-medium transition ${
                      cityKey === ck
                        ? "border-indigo-500 bg-indigo-50 text-indigo-900"
                        : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Baseline OPD Doctors &amp; Float Pool
            </h3>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {Object.entries(metadata.departments).map(([dKey, dLabel]) => (
                <label key={dKey} className="rounded-xl border border-slate-200 p-2.5 text-xs">
                  <span className="block font-medium text-slate-700">{dLabel.split(" ")[0]} Docs</span>
                  <input
                    type="number"
                    min={1}
                    max={25}
                    value={doctors[dKey] ?? 2}
                    onChange={(e) =>
                      setDoctors((prev) => ({ ...prev, [dKey]: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-md border border-slate-200 px-2 py-1 text-sm font-semibold text-slate-900"
                  />
                </label>
              ))}
              <label className="rounded-xl border border-slate-200 p-2.5 text-xs">
                <span className="block font-medium text-slate-700">Float Nurses/d</span>
                <input
                  type="number"
                  min={0}
                  max={30}
                  value={floatPool}
                  onChange={(e) => setFloatPool(Number(e.target.value))}
                  className="mt-1 w-full rounded-md border border-slate-200 px-2 py-1 text-sm font-semibold text-slate-900"
                />
              </label>
            </div>
          </div>

          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Inpatient Ward Bed Capacity
            </h3>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {Object.entries(metadata.wards).map(([wKey]) => (
                <label key={wKey} className="rounded-xl border border-slate-200 p-2.5 text-xs">
                  <span className="block font-medium text-slate-700">{wKey.replace("_", " ")}</span>
                  <input
                    type="number"
                    min={8}
                    max={500}
                    value={wardBeds[wKey] ?? 30}
                    onChange={(e) =>
                      setWardBeds((prev) => ({ ...prev, [wKey]: Number(e.target.value) }))
                    }
                    className="mt-1 w-full rounded-md border border-slate-200 px-2 py-1 text-sm font-semibold text-slate-900"
                  />
                </label>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
            <button
              onClick={handleReset}
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Reference Profile
            </button>
            <button
              onClick={handleSaveCapacity}
              disabled={saving}
              className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
            >
              {saving ? "Applying..." : "Apply Capacity & Re-Solve MILP"}
            </button>
          </div>

          {/* Section 2: Zero-PII Aggregate CSV Upload */}
          <div className="rounded-xl border border-indigo-100 bg-indigo-50/50 p-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-950">
                  <ShieldCheck className="h-4 w-4 text-emerald-600" />
                  Upload Anonymized Aggregate Daily Visits CSV (Zero-PII Enforced)
                </div>
                <p className="mt-1 text-[11px] text-slate-600">
                  Accepts daily counts (<code className="font-mono">date, Total</code> or department/ailment columns, min 35 days). Any PII column (<code className="font-mono">name, patient_id, phone, aadhaar</code>) is automatically blocked.
                </p>
              </div>
              <a
                href={`${API_BASE}/api/data/sample-csv`}
                download="careflow_sample_aggregate.csv"
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-indigo-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-indigo-700 hover:bg-indigo-50"
              >
                <Download className="h-3.5 w-3.5" />
                Sample CSV
              </a>
            </div>

            <label className="mt-3 flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-indigo-300 bg-white px-4 py-3 text-xs font-medium text-indigo-700 hover:bg-indigo-50/50">
              <Upload className="h-4 w-4" />
              <span>Select Aggregate Hospital CSV File</span>
              <input type="file" accept=".csv" onChange={handleFileChange} className="hidden" />
            </label>

            {csvError && (
              <div className="mt-2 rounded-lg border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-700">
                {csvError}
              </div>
            )}
            {csvSuccess && (
              <div className="mt-2 rounded-lg border border-emerald-200 bg-emerald-50 p-2.5 text-xs text-emerald-700">
                {csvSuccess}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
