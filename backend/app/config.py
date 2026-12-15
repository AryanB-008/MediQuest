"""Core domain configuration for CareFlow (Indian District Hospital Operations)."""

from dataclasses import dataclass
from typing import Any, Dict, List


# Reference Hospital Profiles across Indian Regions (Open-Meteo live forecast coordinates)
CITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "lucknow": {
        "name": "District Civil Hospital (Lucknow Reference Profile)",
        "city": "Lucknow",
        "state": "Uttar Pradesh",
        "latitude": 26.8467,
        "longitude": 80.9462,
        "timezone": "Asia/Kolkata",
    },
    "delhi": {
        "name": "Metro Secondary Hospital (New Delhi Pollution Profile)",
        "city": "New Delhi",
        "state": "Delhi NCR",
        "latitude": 28.6139,
        "longitude": 77.2090,
        "timezone": "Asia/Kolkata",
    },
    "mumbai": {
        "name": "Coastal General Hospital (Mumbai Monsoon Profile)",
        "city": "Mumbai",
        "state": "Maharashtra",
        "latitude": 19.0760,
        "longitude": 72.8777,
        "timezone": "Asia/Kolkata",
    },
    "bengaluru": {
        "name": "Urban Referral Hospital (Bengaluru Profile)",
        "city": "Bengaluru",
        "state": "Karnataka",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "timezone": "Asia/Kolkata",
    },
}

HOSPITAL_LOCATION = CITY_PROFILES["lucknow"]

DEPARTMENTS: List[str] = ["GenMed", "Pediatrics", "Ortho_Trauma"]

DEPARTMENT_LABELS: Dict[str, str] = {
    "GenMed": "General Medicine",
    "Pediatrics": "Pediatrics",
    "Ortho_Trauma": "Orthopedics & Trauma",
}

HIERARCHY_TREE: Dict[str, List[str]] = {
    "GenMed": ["Febrile_Viral", "Respiratory_Infection", "Gastrointestinal"],
    "Pediatrics": ["Pediatric_Fever_Viral", "Pediatric_Respiratory"],
    "Ortho_Trauma": ["Trauma_Fracture"],
}

AILMENTS: List[str] = [
    ailment for dept in DEPARTMENTS for ailment in HIERARCHY_TREE[dept]
]

AILMENT_TO_DEPT: Dict[str, str] = {
    ailment: dept for dept, ailments in HIERARCHY_TREE.items() for ailment in ailments
}

ALL_SERIES: List[str] = ["Total"] + DEPARTMENTS + AILMENTS


@dataclass(frozen=True)
class AilmentClinicalProfile:
    ailment: str
    label: str
    department: str
    idsp_syndrome: str
    idsp_syndrome_label: str
    p_admit: float
    mean_los_days: float
    los_distribution: List[float]  # Probability mass for LOS = 1..10 days
    primary_ward: str
    icu_escalation_share: float
    base_daily_mean: float


AILMENT_PROFILES: Dict[str, AilmentClinicalProfile] = {
    "Febrile_Viral": AilmentClinicalProfile(
        ailment="Febrile_Viral",
        label="Febrile & Vector-Borne Viral",
        department="GenMed",
        idsp_syndrome="Acute_Febrile_Syndrome",
        idsp_syndrome_label="IDSP S-Form: Acute Febrile Illness (<7d)",
        p_admit=0.11,
        mean_los_days=4.2,
        los_distribution=[0.05, 0.12, 0.22, 0.24, 0.17, 0.10, 0.05, 0.03, 0.01, 0.01],
        primary_ward="Fever_Isolation",
        icu_escalation_share=0.08,
        base_daily_mean=58.0,
    ),
    "Respiratory_Infection": AilmentClinicalProfile(
        ailment="Respiratory_Infection",
        label="Acute Respiratory & COPD/ILI",
        department="GenMed",
        idsp_syndrome="ARI_ILI_Syndrome",
        idsp_syndrome_label="IDSP S-Form: ARI / Influenza-Like Illness",
        p_admit=0.16,
        mean_los_days=4.7,
        los_distribution=[0.04, 0.10, 0.18, 0.22, 0.19, 0.12, 0.07, 0.04, 0.02, 0.02],
        primary_ward="General_Ward",
        icu_escalation_share=0.22,
        base_daily_mean=46.0,
    ),
    "Gastrointestinal": AilmentClinicalProfile(
        ailment="Gastrointestinal",
        label="Acute Gastroenteritis & Diarrheal",
        department="GenMed",
        idsp_syndrome="Acute_Diarrheal_Syndrome",
        idsp_syndrome_label="IDSP S-Form: Acute Diarrheal Disease",
        p_admit=0.09,
        mean_los_days=2.6,
        los_distribution=[0.20, 0.34, 0.24, 0.12, 0.06, 0.02, 0.01, 0.01, 0.0, 0.0],
        primary_ward="General_Ward",
        icu_escalation_share=0.04,
        base_daily_mean=34.0,
    ),
    "Pediatric_Fever_Viral": AilmentClinicalProfile(
        ailment="Pediatric_Fever_Viral",
        label="Pediatric Febrile & Exanthem",
        department="Pediatrics",
        idsp_syndrome="Ped_Febrile_Syndrome",
        idsp_syndrome_label="IDSP S-Form: Pediatric Febrile Cluster",
        p_admit=0.12,
        mean_los_days=3.4,
        los_distribution=[0.10, 0.20, 0.28, 0.20, 0.12, 0.06, 0.02, 0.01, 0.01, 0.0],
        primary_ward="Pediatrics_Ward",
        icu_escalation_share=0.07,
        base_daily_mean=30.0,
    ),
    "Pediatric_Respiratory": AilmentClinicalProfile(
        ailment="Pediatric_Respiratory",
        label="Pediatric Bronchiolitis & ARI",
        department="Pediatrics",
        idsp_syndrome="Ped_ARI_Syndrome",
        idsp_syndrome_label="IDSP S-Form: Pediatric Respiratory Distress",
        p_admit=0.15,
        mean_los_days=3.8,
        los_distribution=[0.07, 0.16, 0.24, 0.22, 0.15, 0.09, 0.04, 0.02, 0.01, 0.0],
        primary_ward="Pediatrics_Ward",
        icu_escalation_share=0.11,
        base_daily_mean=26.0,
    ),
    "Trauma_Fracture": AilmentClinicalProfile(
        ailment="Trauma_Fracture",
        label="Road Trauma & Orthopedic Injury",
        department="Ortho_Trauma",
        idsp_syndrome="Injury_Trauma_Syndrome",
        idsp_syndrome_label="IDSP / ER Log: Acute Musculoskeletal Trauma",
        p_admit=0.22,
        mean_los_days=5.0,
        los_distribution=[0.04, 0.09, 0.16, 0.20, 0.18, 0.14, 0.09, 0.05, 0.03, 0.02],
        primary_ward="General_Ward",
        icu_escalation_share=0.18,
        base_daily_mean=24.0,
    ),
}


@dataclass(frozen=True)
class DepartmentOPDCapacity:
    department: str
    baseline_doctors: int
    shift_hours: float
    mean_consult_minutes: float
    peak_hour_share: float  # Fraction of daily arrivals hitting the peak hour
    slots_per_extra_session: int
    max_extra_sessions: int
    target_wait_minutes: float
    extra_session_cost_inr: int


OPD_CAPACITY: Dict[str, DepartmentOPDCapacity] = {
    "GenMed": DepartmentOPDCapacity(
        department="GenMed",
        baseline_doctors=5,
        shift_hours=6.0,
        mean_consult_minutes=5.6,
        peak_hour_share=0.19,
        slots_per_extra_session=36,
        max_extra_sessions=2,
        target_wait_minutes=22.0,
        extra_session_cost_inr=4500,
    ),
    "Pediatrics": DepartmentOPDCapacity(
        department="Pediatrics",
        baseline_doctors=3,
        shift_hours=6.0,
        mean_consult_minutes=6.2,
        peak_hour_share=0.20,
        slots_per_extra_session=28,
        max_extra_sessions=2,
        target_wait_minutes=20.0,
        extra_session_cost_inr=4200,
    ),
    "Ortho_Trauma": DepartmentOPDCapacity(
        department="Ortho_Trauma",
        baseline_doctors=2,
        shift_hours=6.0,
        mean_consult_minutes=12.0,
        peak_hour_share=0.18,
        slots_per_extra_session=18,
        max_extra_sessions=1,
        target_wait_minutes=22.0,
        extra_session_cost_inr=5000,
    ),
}

WARDS: List[str] = ["General_Ward", "Fever_Isolation", "Pediatrics_Ward", "ICU_HDU"]

WARD_LABELS: Dict[str, str] = {
    "General_Ward": "General Medicine & Surgical Ward",
    "Fever_Isolation": "Fever & Vector Isolation Ward",
    "Pediatrics_Ward": "Pediatrics Inpatient Ward",
    "ICU_HDU": "ICU / High Dependency Unit",
}

WARD_BEDS: Dict[str, int] = {
    "General_Ward": 112,
    "Fever_Isolation": 56,
    "Pediatrics_Ward": 54,
    "ICU_HDU": 34,
}

# Float nurses & convertible bed constraints for OR-Tools MILP
TOTAL_FLOAT_NURSES_PER_DAY = 8
BEDS_PER_FLOAT_NURSE = 3  # 1 float nurse unlocks/supports 3 surge beds smoothly
MAX_CONVERTIBLE_GENERAL_TO_FEVER = 14
MAX_CONVERTIBLE_GENERAL_TO_PED = 8
FLOAT_NURSE_COST_INR = 1800
BED_CONVERSION_COST_INR = 950

# Evaluation / Forecast Horizons
MAX_FORECAST_HORIZON = 14
QUANTILES: List[float] = [0.10, 0.50, 0.80, 0.90]
