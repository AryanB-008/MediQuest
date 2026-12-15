# CareFlow: Hospital Demand and Prescriptive Capacity Intelligence

**MediQuest AI 2027 — Challenge 3 Prototype**

CareFlow shifts hospital operations planning from reactive thresholds to **Prescriptive Operations Research under Uncertainty**, combining:

1. **Hierarchical Time-Series Quantile Forecasting + Conformal Calibration (CQR)**
   - Models a coherent `Total Hospital → Department (GenMed, Pediatrics, Ortho_Trauma) → Ailment (IDSP 'P'-form clusters)` hierarchy using multi-horizon **LightGBM Quantile Regression** ($\alpha \in \{0.10, 0.50, 0.80, 0.90\}$), **MinT-Shrink reconciliation**, and **Split Conformalized Quantile Regression (CQR)**.
   - Driven by real **Open-Meteo Historical Weather & Air Quality (Lucknow, UP, 2023–2026, CC BY 4.0)** converted to Indian CPCB AQI, plus **IDSP 'S'-form syndromic leading indicators** (3–6 day lead before hospital surges).
2. **Erlang-C ($M/M/c$) OPD Queueing & Two-Stage LOS Bed-Flow Engine**
   - Converts department arrival forecasts and consultation times into exact peak-hour wait-time predictions.
   - Simulates multi-day inpatient bed demand across 4 wards (`General_Ward`, `Fever_Isolation`, `Pediatrics_Ward`, `ICU_HDU`) via ailment-specific admission rates $P(\text{Admit}|a)$ and 10-day Length-of-Stay (LOS) discharge cohorts.
3. **OR-Tools CBC MILP Optimization Engine**
   - Minimizes unmet OPD slots, excess wait times, and ward bed overflow subject to real hospital constraints (extra evening OPD sessions, float nurse pool, convertible beds) and outputs human-approvable **Action Cards**.
4. **Constraint-Aware Scenario Copilot + TreeSHAP Attribution**
   - Parses natural-language what-if shocks (e.g., *"What if 2 General Medicine doctors take leave on Friday and AQI crosses 350?"*) into LightGBM + OR-Tools parameters and explains surges using exact **TreeSHAP** driver percentages.

## Quickstart

```bash
# 1. Run backend & tests
.venv/bin/python -m pytest -v

# 2. Launch FastAPI (:8000) + Next.js production UI (:3000)
chmod +x run_careflow.sh
./run_careflow.sh
```
