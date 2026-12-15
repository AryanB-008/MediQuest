"""End-to-end verification tests for CareFlow forecasting, queueing, LOS, MILP, Copilot, and FastAPI."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from backend.app.capacity_engine import compute_erlang_c_metrics, simulate_capacity_horizon
from backend.app.config import DEPARTMENTS, HIERARCHY_TREE, WARDS
from backend.app.copilot import parse_what_if_constraints, run_scenario_copilot
from backend.app.data_pipeline import load_or_build_dataset
from backend.app.forecasting import CareFlowForecaster
from backend.app.main import app
from backend.app.optimizer import solve_capacity_milp


def test_hierarchical_coherence_and_quantile_monotonicity():
    ops_df, _ = load_or_build_dataset()
    forecaster = CareFlowForecaster.load_or_train(ops_df)
    fc = forecaster.forecast_horizon(ops_df, horizon_days=7)
    assert len(fc["days"]) == 7

    for day in fc["days"]:
        series = day["series"]
        for q in ("q10", "q50", "q80", "q90"):
            dept_sum = sum(series[d][q] for d in DEPARTMENTS)
            assert math.isclose(series["Total"][q], dept_sum, abs_tol=0.5)
            for dept, ailments in HIERARCHY_TREE.items():
                ail_sum = sum(series[a][q] for a in ailments)
                assert math.isclose(series[dept][q], ail_sum, abs_tol=0.5)

        for s_name, qmap in series.items():
            assert qmap["q10"] <= qmap["q50"] <= qmap["q80"] <= qmap["q90"], s_name

        # SHAP breakdown exists and sums near 100%
        groups = day["shap_drivers_total"]["driver_groups"]
        assert len(groups) >= 3
        total_share = sum(g["share_pct"] for g in groups)
        assert 98.0 <= total_share <= 102.0


def test_erlang_c_monotonic_with_doctors():
    m4 = compute_erlang_c_metrics(
        daily_arrivals=230.0, doctors=4, mean_consult_minutes=5.6, peak_hour_share=0.19
    )
    m5 = compute_erlang_c_metrics(
        daily_arrivals=230.0, doctors=5, mean_consult_minutes=5.6, peak_hour_share=0.19
    )
    assert m5["avg_wait_minutes"] < m4["avg_wait_minutes"]
    assert m5["utilization_pct"] < m4["utilization_pct"]


def test_los_flow_conservation_and_milp_mitigation():
    ops_df, cohorts_df = load_or_build_dataset()
    forecaster = CareFlowForecaster.load_or_train(ops_df)
    fc = forecaster.forecast_horizon(ops_df, horizon_days=7)

    cap_before = simulate_capacity_horizon(fc["days"], cohorts_df, quantile_key="q90")
    for day in cap_before["days"]:
        for w in WARDS:
            w_info = day["wards"][w]
            expected = w_info["start_occupied"] - w_info["expected_discharges"] + w_info["new_admissions"]
            assert math.isclose(w_info["projected_bed_demand"], expected, abs_tol=0.3)

    milp = solve_capacity_milp(fc["days"], cap_before)
    assert milp["solver_status"] in ("OPTIMAL", "FEASIBLE")

    cap_after = simulate_capacity_horizon(
        fc["days"], cohorts_df, quantile_key="q90", plan_actions=milp["daily_plan"]
    )
    assert cap_after["kpis"]["peak_opd_wait_minutes"] <= cap_before["kpis"]["peak_opd_wait_minutes"]
    assert cap_after["kpis"]["total_unmet_bed_days"] <= cap_before["kpis"]["total_unmet_bed_days"]


def test_copilot_constraint_parsing_and_simulation():
    ops_df, cohorts_df = load_or_build_dataset()
    forecaster = CareFlowForecaster.load_or_train(ops_df)
    fc = forecaster.forecast_horizon(ops_df, horizon_days=7)

    parsed = parse_what_if_constraints(
        "What if 2 General Medicine doctors take leave on Friday and AQI crosses 350?",
        fc["days"],
    )
    assert parsed["doctor_delta"].get("GenMed") == -2
    assert parsed["aqi_override"] == 350.0
    assert isinstance(parsed["target_day_index"], list) and len(parsed["target_day_index"]) >= 1

    res = run_scenario_copilot(
        "What if 2 General Medicine doctors take leave on Friday and AQI crosses 350?",
        ops_df,
        cohorts_df,
        forecaster,
        horizon_days=7,
    )
    assert "SHAP" in res["explanation"] or "TreeSHAP" in res["explanation"]
    assert res["capacity_after"]["kpis"]["peak_opd_wait_minutes"] <= res["capacity_before"]["kpis"]["peak_opd_wait_minutes"]


def test_fastapi_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ov = client.get("/api/overview?horizon=7&quantile=q90")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert len(ov["forecast"]["days"]) == 7

        cards = ov["milp_plan"]["action_cards"]
        first_ids = [c["card_id"] for c in cards[:3]]
        r_sim = client.post(
            "/api/plan/simulate",
            json={"horizon_days": 7, "quantile": "q90", "approved_card_ids": first_ids},
        )
        assert r_sim.status_code == 200
        assert r_sim.json()["approved_count"] == len(first_ids)

        r_cop = client.post(
            "/api/copilot/query",
            json={"query": "Suppose rainfall hits 85 mm and fever spikes 40%", "horizon_days": 7, "quantile": "q90"},
        )
        assert r_cop.status_code == 200
        assert r_cop.json()["parsed_constraints"]["rainfall_override"] == 85.0

        r_eval = client.get("/api/evaluation")
        assert r_eval.status_code == 200
        ev = r_eval.json()
        assert len(ev["forecasting_evaluation"]["comparison"]) == 3
        assert len(ev["forecasting_evaluation"].get("by_horizon", [])) >= 3
        assert len(ev["forecasting_evaluation"].get("per_series", {})) == 10
        assert ev["surge_backtest_30d"]["surge_days_evaluated"] == 30

        # City profile switch endpoint (e.g., Delhi)
        r_city = client.post("/api/config/city", json={"city_key": "delhi"})
        assert r_city.status_code == 200
        assert r_city.json()["city_key"] == "delhi"

        # Capacity override endpoint
        r_cfg = client.post(
            "/api/config/capacity",
            json={
                "doctors": {"GenMed": 3, "Pediatrics": 2, "Ortho_Trauma": 2},
                "ward_beds": {"General_Ward": 100, "Fever_Isolation": 40, "Pediatrics_Ward": 44, "ICU_HDU": 28},
                "float_nurses_pool": 6,
            },
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["capacity_config"]["doctors"]["GenMed"] == 3

        # Zero-PII CSV guardrail must reject any PII column with 400
        bad_csv = "date,patient_name,Total\n2026-10-01,John Doe,200\n"
        r_bad = client.post("/api/data/upload-csv", json={"csv_text": bad_csv})
        assert r_bad.status_code == 400
        assert "PII" in r_bad.json()["detail"]

        # Valid anonymized aggregate sample CSV round-trip + reset
        r_sample = client.get("/api/data/sample-csv")
        assert r_sample.status_code == 200
        r_good = client.post(
            "/api/data/upload-csv",
            json={"csv_text": r_sample.text, "dataset_label": "Test Hospital CSV"},
        )
        assert r_good.status_code == 200
        assert r_good.json()["rows"] >= 35

        r_reset = client.post("/api/data/reset")
        assert r_reset.status_code == 200
