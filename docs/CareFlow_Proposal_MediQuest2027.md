# CareFlow: Hospital Demand and Prescriptive Capacity Intelligence
**MediQuest AI 2027 — Proposal Draft (Challenge 3)**

---

## A. Title Page
- **Challenge:** CareFlow: Hospital Demand and Capacity Intelligence (Challenge 3)
- **Team Name:** *[Insert Team Name]*
- **Members, Colleges & Entry Routes:** *[Insert Member Names, Colleges, Entry Routes]*

---

## B. Summary (~195 words)
Hospitals face recurring demand volatility across outpatient departments (OPD) and inpatient wards, where sudden seasonal or syndromic surges cause long waiting times, overcrowded isolation wards, and reactive staffing decisions. CareFlow transforms hospital planning from reactive thresholds into **Prescriptive Operations Research under Uncertainty**.

CareFlow forecasts patient demand coherently across a hierarchical clinical tree (`Total Hospital → Department → IDSP Ailment`) using **LightGBM Quantile Regression** ($\alpha = 0.50, 0.80, 0.90$), **MinT-Shrink hierarchical reconciliation**, and **Conformalized Quantile Regression (CQR)**. Real historical Indian weather and air quality data (Open-Meteo, Lucknow, 2023–2026) and IDSP-structured syndromic leading indicators (`S`-form community trends) drive forecasts 1–14 days ahead, explained via **TreeSHAP** feature attributions.

Forecasted demand feeds into an **Erlang-C ($M/M/c$) queueing model** for OPD wait times and a **Two-Stage Length-of-Stay (LOS) inflow–outflow bed engine**. A **Google OR-Tools CBC Mixed-Integer Linear Program (MILP)** computes optimal doctor session additions, float-nurse deployments, and bed conversions as human-approvable **Action Cards**, alongside a **Constraint-Aware Scenario Copilot**. CareFlow supports hospital administrators strictly for operational planning; it performs no diagnosis or patient triage.

---

## C. Problem and Users (~360 words)
### Care Setting and Existing Workflow
District and secondary hospitals must coordinate OPD consultation rooms, specialty doctors, inpatient ward beds, and nursing staff across shifting seasonal disease burdens. In current workflows, administrators rely on static bed counts, backward-looking attendance averages, and manual roster adjustments. When respiratory or vector-borne surges arrive, OPD queues lengthen rapidly and inpatient wards hit bottlenecks several days later due to multi-day patient stays.

### Who Is Affected?
Hospital administrators and Medical Superintendents bear responsibility for preventing overcrowding without overspending limited budgets. OPD managers must schedule consultation sessions and manage doctor leave. Doctors and nurses experience acute burnout when utilization exceeds safe ratios, while patients face prolonged clinic waits and delayed ward admissions.

Published Indian evidence underscores this operational gap. A NITI Aayog assessment of district hospitals reported an average bed occupancy rate of 57%, yet identified 263 hospitals operating above 80% occupancy. Similarly, a Comptroller and Auditor General (CAG) audit of six district hospitals in Uttar Pradesh documented a 57% increase in OPD patient load between 2014–15 and 2018–19 alongside rising doctor workload and patient wait times.

### Decisions Supported by CareFlow
CareFlow answers four concrete operational questions for administrators:
1. **Demand & Tail Risk:** What is the expected (`q50`) and 90th-percentile surge (`q90`) demand per department and ailment over the next 7–14 days?
2. **Root Cause:** Which environmental or syndromic signals (e.g., AQI spikes, monsoon rainfall lags, IDSP `S`-form fever clusters) are driving the surge?
3. **Downstream Bottlenecks:** Which OPD clinics will breach wait-time targets and which inpatient wards will overflow days later given ailment-specific admission rates and Length-of-Stay?
4. **Optimal Mitigation:** Which exact doctor sessions, float nurses, and convertible beds should be approved today to eliminate shortages at minimum cost?

### Stakeholder Validation Plan
Initial design is grounded in NITI Aayog and UP CAG district hospital audits and IDSP surveillance protocols. Prior to final submission, the team will conduct structured walkthroughs with hospital administrators and OPD coordinators to validate shift constraints, bed-conversion feasibility, and approval card clarity.

---

## D. Solution and Feasibility (~390 words + Architecture)
### Proposed Architecture
1. **Hierarchical Quantile Forecasting (`LightGBM + MinT-Shrink + CQR`):** Forecasts all 10 series (`Total`, `GenMed`, `Pediatrics`, `Ortho_Trauma`, and 6 IDSP ailment clusters) across horizons 1–14 days. MinT reconciliation guarantees bottom-up additivity, while CQR calibrates 90th-percentile surge bounds so warnings trigger on tail risk rather than averages.
2. **SHAP Driver Attribution:** `shap.TreeExplainer` extracts real LightGBM feature contributions grouped into Syndromic Leading Signals, Weather/Rainfall, Air Quality/Temperature, Calendar Cycles, and Momentum.
3. **Capacity Engine (`Erlang-C + Two-Stage LOS`):**
   - *OPD Queueing:* Exact $M/M/c$ Erlang-C formula maps peak-hour arrival rate and doctor count to expected wait minutes and utilization.
   - *Inpatient Bed Flow:* $\text{Projected Bed Demand}_t = \text{Occupied}_t - \text{Expected Discharges}_t + \sum_a (\text{Arrivals}_{a,t} \times P(\text{Admit}|a))$, tracking 10-day LOS survival cohorts across `General_Ward`, `Fever_Isolation`, `Pediatrics_Ward`, and `ICU_HDU`.
4. **OR-Tools MILP Optimizer:** Solves a Mixed-Integer Linear Program choosing extra evening OPD sessions, float-nurse allocations, and `General_Ward` bed conversions to minimize wait penalties, unmet beds, and operational cost.
5. **Constraint-Aware Scenario Copilot:** Extracts structured constraints (`doctor_delta`, `bed_delta`, `aqi_override`, `rainfall_override`, `target_day`) from natural-language queries, re-runs LightGBM + OR-Tools, and delivers SHAP-grounded briefings.

### Why Simpler Approaches Are Insufficient
Static capacity alerts react only after wards are full. Single-series point forecasts fail when department totals disagree with ailment breakdowns, and comparing raw arrivals to bed counts misses 3–5 day lagged bed crunches caused by multi-day Length-of-Stay.

### User Journey & Build Plan (to 25 January)
An administrator opens the Next.js dashboard, selects a 7- or 14-day horizon and `q90` surge mode, inspects Erlang-C wait curves and LOS ward bottlenecks, tests what-if staff/weather shocks in the Scenario Copilot, and clicks **Approve** on OR-Tools Action Cards to watch projected shortages resolve.
- **Completed by Dec 15:** Real Open-Meteo ingestion, IDSP-structured dataset, MinT+CQR LightGBM pipeline, Erlang-C + LOS engine, OR-Tools MILP optimizer, FastAPI backend, Next.js dashboard, and automated `pytest` suite.
- **Dec 16 – Jan 10:** Stakeholder feedback with OPD/hospital planners, refinement of shift/nurse constraints, and live Open-Meteo forecast feed integration.
- **Jan 11 – Jan 25:** Cloud deployment, final backtest stress-testing, demo video, and competition submission package.

---

## E. Data and Responsible AI (~290 words)
### Data Sources, Licenses & Zero PII
- **Open-Meteo Historical Weather & Air Quality API (CC BY 4.0):** 1,440 days (Jan 2023 – Dec 2026) of real daily temperature, precipitation, humidity, and PM2.5 (converted to Indian CPCB AQI) for Lucknow, Uttar Pradesh. Contains zero personal data.
- **IDSP-Structured Synthetic Hospital Operations Layer (Apache 2.0):** Clearly labelled synthetic daily records generated from Open-Meteo exogenous drivers, modeling IDSP `S`-form syndromic leading indicators (3–6 day lead) feeding `P`-form ailment arrivals and 10-day LOS ward cohorts. Contains zero real patient records.
- **NITI Aayog & UP CAG Public Audit Baselines:** Used solely for calibrating hospital bed scale (256 beds, ~59.8% baseline occupancy) and OPD staffing ratios.

### Baselines & Verification
On a strict chronological test split (final 15% of dates, horizons 1–14 days), CareFlow Hierarchical CQR was benchmarked against **Seasonal Naive** and **Standard Flat LightGBM**:
- **Total Hospital:** MAE improved from `46.73` (Naive) and `45.67` (Flat LGBM) to **`44.55`**; surge-tail `Pinball-90` loss improved from `25.84` (Naive) and `14.03` (Flat LGBM) to **`12.15`** (`87.1%` P90 coverage).
- **Department Average:** MAE improved to **`19.14`** (vs `23.11` Naive, `20.01` Flat) and `Pinball-90` to **`5.95`**.

### Human Oversight & Known Limits
All staffing and bed-conversion recommendations require explicit administrator approval in the UI before actioning. CareFlow strictly models aggregate operational flow—it performs no clinical diagnosis, patient triage, or treatment advice. Known limits include reliance on synthetic hospital visit counts calibrated to reference audits rather than live hospital HIS logs, and steady-state Erlang-C approximations during peak shift windows.

---

## F. Impact and Business Case (~250 words)
### Measured Decision Impact (30-Day Historical Surge Backtest)
Across the 30 highest-demand surge days in the held-out evaluation window, comparing static baseline staffing against CareFlow Forecast (`q90`) + OR-Tools MILP approval demonstrated:
- **Peak OPD Wait Time:** Reduced from **40.8 min** to **7.9 min** (**-80.7%**).
- **Inpatient Bed Overflow Days:** Reduced from **24 / 30 surge days** (`356.7` unmet bed-patient-days) to **0 / 30 days** (**-100.0%**).
- **Unmet OPD Slots:** Reduced from **421.6 slots** to **0.0 slots** (**-100.0%**).

### Adoption & Cost Profile
Target adopters are 200–500 bed district hospitals, state health mission command centers (NHM), and mid-sized private hospitals in India. Because CareFlow relies on lightweight tabular LightGBM models, open-source OR-Tools CBC MILP, and public weather/IDSP feeds, inference runs on a standard CPU VM (2–4 vCPU, 4 GB RAM) with zero GPU requirement—costing under **\$25–\$40/month** in cloud hosting (or zero marginal software cost on-premise) while avoiding costly ad-hoc locum/diversion penalties.

---

## G. Team Plan (~120 words)
- **ML & Operations Research Lead:** Time-series feature engineering, LightGBM Quantile + MinT/CQR reconciliation, SHAP integration, Erlang-C / LOS / OR-Tools MILP formulation.
- **Full-Stack & API Engineer:** FastAPI backend services, Constraint-Aware Scenario Copilot, Next.js + Recharts interactive command dashboard.
- **Healthcare Domain & Validation Lead:** IDSP syndromic mapping, NITI Aayog / UP CAG calibration, stakeholder interviews, responsible AI compliance, and proposal synthesis.
*[Update with specific member names, hours/week availability, and skills before PDF export.]*

---

## H. Future Plan: Next 90 Days (~180 words)
- **Days 1–30 (Hospital Calibration & Validation):** Conduct interviews with 3+ district hospital OPD/nursing superintendents; ingest anonymized aggregate HIS daily visit CSVs from a pilot partner to replace synthetic visit curves while retaining strict zero-PII boundaries.
- **Days 31–60 (Live Automated Feeds & Shift Constraints):** Integrate live Open-Meteo 14-day weather/AQI forecast APIs, NCDC IDSP weekly outbreak PDF parsers, and hospital-specific nurse roster/overtime labor rules into the OR-Tools solver.
- **Days 61–90 (Shadow Pilot & Measurable Target):** Run a 30-day prospective shadow deployment generating daily 7-day operational briefs. **Day-90 Target:** Achieve $\ge 15\%$ reduction in forecast WAPE over hospital moving averages and $\ge 40\%$ reduction in simulated peak-hour OPD wait breaches across shadow review weeks.

---

## I. Our Own Thinking (~185 words)
Three key architectural pivots shaped CareFlow beyond an initial prototype:
1. **Rejected Flat Point Forecasting:** Predicting total visits independently from ailments produced incoherent totals and missed tail surges. Switching to **MinT-Shrink hierarchical reconciliation + Conformalized Quantile Regression (CQR)** improved Total `Pinball-90` from `14.03` to `12.15` while guaranteeing exact additivity.
2. **Rejected Arrival-vs-Bed Thresholds:** Comparing daily arrivals to total beds misses multi-day bottlenecks. Incorporating **ailment-specific admission rates and 10-day LOS cohorts** exposed lagged ward crunches 3–5 days after OPD spikes.
3. **Rejected Free-Form LLM Advice:** Asking an LLM to invent staffing numbers risks hallucinated capacity math. Restricting the LLM/NLP layer to **structured constraint extraction + TreeSHAP narration**, while delegating all staffing and bed decisions to **OR-Tools CBC MILP**, guarantees feasible, auditable recommendations.

---

## J. AI-Use and Originality Declaration (~140 words)
All code, models, and proposal text were newly created for MediQuest AI 2027. AI coding assistants were used to accelerate Python/TypeScript boilerplate scaffolding, refine OR-Tools MILP constraint formulations, and edit documentation clarity. Every generated mathematical formula (MinT reconciliation, CQR calibration, Erlang-C queueing, LOS cohort balance, and MILP constraints), dataset script, and evaluation result was independently verified by the team through custom `pytest` unit/integration tests and chronological backtesting (`tests/test_careflow.py`), with observed outputs audited directly before inclusion. No external hackathon submissions or proprietary clinical datasets were copied.

---

## K. References
1. Open-Meteo Historical Weather & Air Quality APIs (CC BY 4.0): https://open-meteo.com/en/docs/historical-weather-api
2. National Centre for Disease Control (NCDC), India — Integrated Disease Surveillance Programme (IDSP) Weekly Outbreak Reports: https://ncdc.mohfw.gov.in/
3. NITI Aayog (2021), *Best Practices in the Performance of District Hospitals in India*.
4. Comptroller and Auditor General of India (CAG), *Audit Report on District Hospitals in Uttar Pradesh*.
5. Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). *Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization*. JASA.
6. Romano, Y., Patterson, E., & Candès, E. (2019). *Conformalized Quantile Regression*. NeurIPS.
7. Rostami-Tabar, B., & Hyndman, R. J. (2025). *Hierarchical forecasting of emergency medical demand*.
8. CDC NHAMCS Emergency Department Public-Use Documentation & NHS England KH03 Bed Availability Statistics (referenced for clinical mix & LOS structure).
