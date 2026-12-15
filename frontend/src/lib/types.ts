export interface QuantileValues {
  q10: number;
  q50: number;
  q80: number;
  q90: number;
}

export interface ShapDriverGroup {
  driver: string;
  shap_visits: number;
  share_pct: number;
}

export interface ShapFeature {
  feature: string;
  group: string;
  value: number;
  shap_visits: number;
}

export interface ForecastDay {
  horizon_day: number;
  date: string;
  day_name: string;
  exogenous: {
    aqi: number;
    rainfall_mm: number;
    temp_mean_c: number;
  };
  series: Record<string, QuantileValues>;
  shap_drivers_total: {
    base_expected_visits: number;
    driver_groups: ShapDriverGroup[];
    top_features: ShapFeature[];
  };
}

export interface OPDDeptMetrics {
  department: string;
  doctors: number;
  baseline_doctors: number;
  extra_sessions_added: number;
  forecast_arrivals: number;
  peak_arrivals_per_hr: number;
  capacity_per_hr: number;
  utilization_pct: number;
  prob_wait_pct: number;
  avg_wait_minutes: number;
  avg_queue_length: number;
  daily_slot_capacity: number;
  slot_shortage: number;
  status: "NORMAL" | "WATCH" | "CRITICAL";
}

export interface WardMetrics {
  ward: string;
  label: string;
  base_beds: number;
  effective_beds: number;
  start_occupied: number;
  expected_discharges: number;
  new_admissions: number;
  projected_bed_demand: number;
  utilization_pct: number;
  bed_shortage: number;
  converted_delta: number;
  float_nurses_assigned: number;
  status: "NORMAL" | "WATCH" | "CRITICAL";
}

export interface CapacityDay {
  horizon_day: number;
  date: string;
  day_name: string;
  opd: Record<string, OPDDeptMetrics>;
  wards: Record<string, WardMetrics>;
  ailment_admissions: Record<string, number>;
  summary: {
    total_opd_demand: number;
    peak_dept_wait_minutes: number;
    total_opd_slot_shortage: number;
    total_bed_demand: number;
    total_effective_beds: number;
    total_bed_utilization_pct: number;
    total_bed_shortage: number;
  };
}

export interface CapacityWarning {
  horizon_day: number;
  date: string;
  type: "OPD_QUEUE" | "INPATIENT_BED";
  resource: string;
  severity: "WATCH" | "CRITICAL";
  metric: string;
}

export interface CapacityKPIs {
  peak_opd_wait_minutes: number;
  peak_bed_utilization_pct: number;
  total_unmet_bed_days: number;
  total_unmet_opd_slots: number;
  critical_alert_count: number;
  total_warning_count: number;
}

export interface CapacityHorizonResult {
  quantile_used: string;
  days: CapacityDay[];
  warnings: CapacityWarning[];
  kpis: CapacityKPIs;
}

export interface ActionCard {
  card_id: string;
  horizon_day: number;
  date: string;
  category: "OPD_SESSION" | "BED_CONVERSION" | "FLOAT_NURSE";
  resource: string;
  resource_label: string;
  title: string;
  detail: string;
  wait_before_min?: number;
  wait_after_min?: number;
  cost_inr: number;
}

export interface MilpPlan {
  solver_status: string;
  solver_engine: string;
  action_cards: ActionCard[];
  total_estimated_cost_inr: number;
}

export interface HistoricalDay {
  date: string;
  Total: number;
  GenMed: number;
  Pediatrics: number;
  Ortho_Trauma: number;
  Febrile_Viral: number;
  Respiratory_Infection: number;
  Gastrointestinal: number;
  Pediatric_Fever_Viral: number;
  Pediatric_Respiratory: number;
  Trauma_Fracture: number;
  aqi: number;
  rainfall_mm: number;
  temp_mean: number;
  util_Total_Beds: number;
  S_Acute_Febrile_Syndrome: number;
  S_ARI_ILI_Syndrome: number;
}

export interface CapacityConfig {
  doctors: Record<string, number>;
  ward_beds: Record<string, number>;
  float_nurses_pool: number;
}

export interface OverviewResponse {
  metadata: {
    hospital: {
      name: string;
      city: string;
      state: string;
    };
    city_key?: string;
    available_cities?: Record<string, string>;
    dataset_mode?: string;
    capacity_config?: CapacityConfig;
    departments: Record<string, string>;
    hierarchy_tree: Record<string, string[]>;
    wards: Record<string, { label: string; beds: number }>;
    opd_capacity: Record<
      string,
      {
        baseline_doctors: number;
        mean_consult_minutes: number;
        target_wait_minutes: number;
        slots_per_extra_session: number;
      }
    >;
    ailment_profiles: Record<
      string,
      {
        label: string;
        department: string;
        idsp_syndrome: string;
        p_admit: number;
        mean_los_days: number;
        primary_ward: string;
      }
    >;
  };
  historical_tail: HistoricalDay[];
  forecast: {
    origin_date: string;
    horizon_days: number;
    weather_source?: string;
    days: ForecastDay[];
  };
  capacity_baseline: CapacityHorizonResult;
  milp_plan: MilpPlan;
  capacity_mitigated: CapacityHorizonResult;
}

export interface CopilotResponse {
  query: string;
  extraction_mode: string;
  parsed_constraints: {
    doctor_delta: Record<string, number>;
    bed_delta: Record<string, number>;
    aqi_override: number | null;
    rainfall_override: number | null;
    temp_override: number | null;
    syndromic_multiplier: number;
    budget_limit_inr: number | null;
    target_day_index: number | number[] | string;
  };
  explanation: string;
  peak_day: {
    date: string;
    day_name: string;
    total_demand: number;
    wait_before_min: number;
    wait_after_min: number;
    shap_drivers: ShapDriverGroup[];
  };
  forecast: OverviewResponse["forecast"];
  capacity_before: CapacityHorizonResult;
  capacity_after: CapacityHorizonResult;
  milp_plan: MilpPlan;
}

export interface ModelMetrics {
  mae: number;
  rmse: number;
  wape_pct: number;
  pinball_50: number;
  pinball_80: number;
  pinball_90: number;
  p90_coverage_pct: number;
}

export interface EvaluationResponse {
  forecasting_evaluation: {
    split: {
      train_end: string;
      val_end: string;
      test_start: string;
      test_end: string;
      test_forecast_points: number;
      horizons: string;
    };
    comparison: Array<{
      level: string;
      seasonal_naive: ModelMetrics;
      standard_flat_lgbm: ModelMetrics;
      careflow_hierarchical_quantile: ModelMetrics;
    }>;
    per_series?: Record<
      string,
      {
        naive_mae: number;
        careflow_mae: number;
        careflow_pinball_90: number;
        p90_coverage_pct: number;
      }
    >;
    by_horizon?: Array<{
      horizon_day: number;
      naive_mae: number;
      flat_mae: number;
      careflow_mae: number;
      flat_pinball_90: number;
      careflow_pinball_90: number;
      p90_coverage_pct: number;
    }>;
  };
  surge_backtest_30d: {
    surge_days_evaluated: number;
    static_staffing: {
      mean_peak_opd_wait_min: number;
      bed_overflow_days: number;
      total_unmet_bed_patient_days: number;
      total_unmet_opd_slots: number;
    };
    careflow_milp_approved: {
      mean_peak_opd_wait_min: number;
      bed_overflow_days: number;
      total_unmet_bed_patient_days: number;
      total_unmet_opd_slots: number;
    };
    impact: {
      opd_wait_reduction_pct: number;
      bed_overflow_days_reduction_pct: number;
      unmet_bed_patient_days_reduction_pct: number;
      unmet_opd_slots_reduction_pct: number;
    };
  };
  data_provenance: Array<{
    source: string;
    license: string;
    role: string;
    contains_pii: boolean;
  }>;
}
