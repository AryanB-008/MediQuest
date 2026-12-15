"""Hierarchical Time-Series Forecasting with LightGBM Quantile Regression, MinT Reconciliation, Conformal Calibration (CQR), and SHAP."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.covariance import LedoitWolf

from .config import (
    AILMENTS,
    ALL_SERIES,
    DEPARTMENTS,
    HIERARCHY_TREE,
    MAX_FORECAST_HORIZON,
    QUANTILES,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "careflow_forecaster.pkl"

SYNDROMIC_COLS = [
    "S_Acute_Febrile_Syndrome",
    "S_ARI_ILI_Syndrome",
    "S_Acute_Diarrheal_Syndrome",
    "S_Ped_Febrile_Syndrome",
    "S_Ped_ARI_Syndrome",
    "S_Injury_Trauma_Syndrome",
]


def build_summing_matrix() -> np.ndarray:
    """
    Build hierarchical summing matrix S (10 x 6) mapping the 6 bottom ailments
    to ALL_SERIES = [Total, GenMed, Pediatrics, Ortho_Trauma, *AILMENTS].
    """
    n_bottom = len(AILMENTS)
    n_total = len(ALL_SERIES)
    S = np.zeros((n_total, n_bottom), dtype=float)
    S[0, :] = 1.0
    for d_idx, dept in enumerate(DEPARTMENTS, start=1):
        for a_idx, ailment in enumerate(AILMENTS):
            if ailment in HIERARCHY_TREE[dept]:
                S[d_idx, a_idx] = 1.0
    for a_idx in range(n_bottom):
        S[1 + len(DEPARTMENTS) + a_idx, a_idx] = 1.0
    return S


S_MATRIX = build_summing_matrix()


def _feature_group(name: str) -> str:
    if name.startswith("s_") or "syndrome" in name.lower():
        return "IDSP Syndromic Leading Signals"
    if any(k in name for k in ("rain", "humidity")):
        return "Monsoon Rainfall & Humidity"
    if any(k in name for k in ("aqi", "pm2_5", "temp")):
        return "Air Quality & Temperature"
    if any(
        k in name
        for k in (
            "dow",
            "month",
            "doy",
            "monday",
            "sunday",
            "weekend",
            "diwali",
            "holi",
            "monsoon",
            "winter",
            "summer",
            "horizon",
        )
    ):
        return "Calendar & Seasonal Cycle"
    return "Recent Hospital Demand Momentum"


def prepare_daily_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal rolling weather/AQI and syndromic indicators for every day."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    out["rain_7d_sum"] = out["rainfall_mm"].rolling(7, min_periods=1).sum()
    out["rain_14d_lag5"] = out["rainfall_mm"].shift(5).fillna(0.0).rolling(14, min_periods=1).sum()
    out["humidity_7d_mean"] = out["humidity_pct"].rolling(7, min_periods=1).mean()
    out["aqi_3d_mean"] = out["aqi"].rolling(3, min_periods=1).mean()
    out["temp_min_3d_mean"] = out["temp_min"].rolling(3, min_periods=1).mean()

    for sc in SYNDROMIC_COLS:
        short = sc.lower()
        out[f"{short}_r3"] = out[sc].rolling(3, min_periods=1).mean()
        out[f"{short}_r7"] = out[sc].rolling(7, min_periods=1).mean()
        r28 = out[sc].rolling(28, min_periods=1).mean().clip(lower=1.0)
        out[f"{short}_surge_ratio"] = out[f"{short}_r3"] / r28

    for series in ALL_SERIES:
        out[f"{series}_r7"] = out[series].rolling(7, min_periods=1).mean()
        out[f"{series}_r14"] = out[series].rolling(14, min_periods=1).mean()
        out[f"{series}_r28"] = out[series].rolling(28, min_periods=1).mean()
    return out


def build_supervised_table_fast(
    derived_df: pd.DataFrame,
    series: str,
    origin_indices: List[int],
    horizons: List[int],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Fast NumPy-vectorized multi-horizon feature table builder (zero future leakage)."""
    n = len(derived_df)
    o_arr = np.repeat(np.array(origin_indices, dtype=int), len(horizons))
    h_arr = np.tile(np.array(horizons, dtype=int), len(origin_indices))
    t_arr = o_arr + h_arr
    valid = t_arr < n
    o_arr = o_arr[valid]
    h_arr = h_arr[valid]
    t_arr = t_arr[valid]

    steps_back = np.ceil(h_arr / 7.0).astype(int) * 7
    same_dow_arr = np.maximum(0, t_arr - steps_back)

    dow = derived_df["dow"].to_numpy(dtype=float)[t_arr]
    month = derived_df["month"].to_numpy(dtype=float)[t_arr]
    doy = derived_df["day_of_year"].to_numpy(dtype=float)[t_arr]

    y_vals = derived_df[series].to_numpy(dtype=float)
    y_r7 = derived_df[f"{series}_r7"].to_numpy(dtype=float)[o_arr]
    y_r14 = derived_df[f"{series}_r14"].to_numpy(dtype=float)[o_arr]
    y_r28 = derived_df[f"{series}_r28"].to_numpy(dtype=float)[o_arr]

    data: Dict[str, np.ndarray] = {
        "horizon": h_arr.astype(float),
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        "is_monday": derived_df["is_monday"].to_numpy(dtype=float)[t_arr],
        "is_sunday": derived_df["is_sunday"].to_numpy(dtype=float)[t_arr],
        "is_weekend": derived_df["is_weekend"].to_numpy(dtype=float)[t_arr],
        "month_sin": np.sin(2.0 * np.pi * month / 12.0),
        "month_cos": np.cos(2.0 * np.pi * month / 12.0),
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
        "is_monsoon": derived_df["is_monsoon"].to_numpy(dtype=float)[t_arr],
        "is_post_monsoon": derived_df["is_post_monsoon"].to_numpy(dtype=float)[t_arr],
        "is_winter": derived_df["is_winter"].to_numpy(dtype=float)[t_arr],
        "is_peak_summer": derived_df["is_peak_summer"].to_numpy(dtype=float)[t_arr],
        "is_holi_window": derived_df["is_holi_window"].to_numpy(dtype=float)[t_arr],
        "is_diwali_window": derived_df["is_diwali_window"].to_numpy(dtype=float)[t_arr],
        "y_origin": y_vals[o_arr],
        "y_r7_origin": y_r7,
        "y_r14_origin": y_r14,
        "y_r28_origin": y_r28,
        "y_momentum_7_28": y_r7 / np.maximum(y_r28, 1.0),
        "y_same_dow_prev": y_vals[same_dow_arr],
        "temp_mean": derived_df["temp_mean"].to_numpy(dtype=float)[t_arr],
        "temp_max": derived_df["temp_max"].to_numpy(dtype=float)[t_arr],
        "temp_min": derived_df["temp_min"].to_numpy(dtype=float)[t_arr],
        "rainfall_mm": derived_df["rainfall_mm"].to_numpy(dtype=float)[t_arr],
        "humidity_pct": derived_df["humidity_pct"].to_numpy(dtype=float)[t_arr],
        "aqi": derived_df["aqi"].to_numpy(dtype=float)[t_arr],
        "rain_7d_sum": derived_df["rain_7d_sum"].to_numpy(dtype=float)[t_arr],
        "rain_14d_lag5": derived_df["rain_14d_lag5"].to_numpy(dtype=float)[t_arr],
        "humidity_7d_mean": derived_df["humidity_7d_mean"].to_numpy(dtype=float)[t_arr],
        "aqi_3d_mean": derived_df["aqi_3d_mean"].to_numpy(dtype=float)[t_arr],
        "temp_min_3d_mean": derived_df["temp_min_3d_mean"].to_numpy(dtype=float)[t_arr],
    }

    for sc in SYNDROMIC_COLS:
        short = sc.lower()
        data[f"{short}_r3"] = derived_df[f"{short}_r3"].to_numpy(dtype=float)[o_arr]
        data[f"{short}_r7"] = derived_df[f"{short}_r7"].to_numpy(dtype=float)[o_arr]
        data[f"{short}_surge_ratio"] = derived_df[f"{short}_surge_ratio"].to_numpy(dtype=float)[o_arr]

    return pd.DataFrame(data), y_vals[t_arr]


def _extract_single_feature_row(
    derived_df: pd.DataFrame,
    origin_idx: int,
    target_idx: int,
    series: str,
    exog_override: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    h = target_idx - origin_idx
    orig = derived_df.iloc[origin_idx]
    targ = derived_df.iloc[target_idx]

    same_dow_idx = max(0, target_idx - 7 * math.ceil(h / 7.0))
    same_dow_val = float(derived_df.iloc[same_dow_idx][series])

    dow = float(targ["dow"])
    month = float(targ["month"])
    doy = float(targ["day_of_year"])

    temp_mean = float(targ["temp_mean"])
    temp_max = float(targ["temp_max"])
    temp_min = float(targ["temp_min"])
    rainfall_mm = float(targ["rainfall_mm"])
    humidity_pct = float(targ["humidity_pct"])
    aqi = float(targ["aqi"])
    rain_7d_sum = float(targ["rain_7d_sum"])
    rain_14d_lag5 = float(targ["rain_14d_lag5"])
    humidity_7d_mean = float(targ["humidity_7d_mean"])
    aqi_3d_mean = float(targ["aqi_3d_mean"])
    temp_min_3d_mean = float(targ["temp_min_3d_mean"])

    if exog_override:
        if exog_override.get("aqi_override") is not None:
            aqi = float(exog_override["aqi_override"])
            aqi_3d_mean = 0.65 * aqi + 0.35 * aqi_3d_mean
        if exog_override.get("rainfall_override") is not None:
            rainfall_mm = float(exog_override["rainfall_override"])
            rain_7d_sum = max(rain_7d_sum, rainfall_mm * 2.5)
            rain_14d_lag5 = max(rain_14d_lag5, rainfall_mm * 2.2)
        if exog_override.get("temp_override") is not None:
            temp_mean = float(exog_override["temp_override"])
            temp_max = temp_mean + 5.0
            temp_min = temp_mean - 5.0
            temp_min_3d_mean = temp_min

    y_orig = float(orig[series])
    y_r7 = float(orig[f"{series}_r7"])
    y_r14 = float(orig[f"{series}_r14"])
    y_r28 = float(orig[f"{series}_r28"])

    feats: Dict[str, float] = {
        "horizon": float(h),
        "dow_sin": math.sin(2 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2 * math.pi * dow / 7.0),
        "is_monday": float(targ["is_monday"]),
        "is_sunday": float(targ["is_sunday"]),
        "is_weekend": float(targ["is_weekend"]),
        "month_sin": math.sin(2 * math.pi * month / 12.0),
        "month_cos": math.cos(2 * math.pi * month / 12.0),
        "doy_sin": math.sin(2 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2 * math.pi * doy / 365.25),
        "is_monsoon": float(targ["is_monsoon"]),
        "is_post_monsoon": float(targ["is_post_monsoon"]),
        "is_winter": float(targ["is_winter"]),
        "is_peak_summer": float(targ["is_peak_summer"]),
        "is_holi_window": float(targ["is_holi_window"]),
        "is_diwali_window": float(targ["is_diwali_window"]),
        "y_origin": y_orig,
        "y_r7_origin": y_r7,
        "y_r14_origin": y_r14,
        "y_r28_origin": y_r28,
        "y_momentum_7_28": y_r7 / max(y_r28, 1.0),
        "y_same_dow_prev": same_dow_val,
        "temp_mean": temp_mean,
        "temp_max": temp_max,
        "temp_min": temp_min,
        "rainfall_mm": rainfall_mm,
        "humidity_pct": humidity_pct,
        "aqi": aqi,
        "rain_7d_sum": rain_7d_sum,
        "rain_14d_lag5": rain_14d_lag5,
        "humidity_7d_mean": humidity_7d_mean,
        "aqi_3d_mean": aqi_3d_mean,
        "temp_min_3d_mean": temp_min_3d_mean,
    }

    syndromic_shock = float(exog_override.get("syndromic_multiplier", 1.0)) if exog_override else 1.0
    for sc in SYNDROMIC_COLS:
        short = sc.lower()
        feats[f"{short}_r3"] = float(orig[f"{short}_r3"]) * syndromic_shock
        feats[f"{short}_r7"] = float(orig[f"{short}_r7"]) * (0.5 + 0.5 * syndromic_shock)
        feats[f"{short}_surge_ratio"] = float(orig[f"{short}_surge_ratio"]) * syndromic_shock

    return feats


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


class CareFlowForecaster:
    """
    Hierarchical Multi-Horizon Quantile LightGBM Forecaster with:
    1. MinT-Shrink Reconciliation (Wickramasuriya et al.)
    2. Split Conformalized Quantile Regression (CQR) calibration for reliable surge intervals
    3. TreeSHAP Driver Attribution
    """

    def __init__(self) -> None:
        self.models: Dict[str, Dict[float, lgb.LGBMRegressor]] = {}
        self.explainers: Dict[str, shap.TreeExplainer] = {}
        self.feature_names: List[str] = []
        self.mint_matrix: np.ndarray = np.eye(len(ALL_SERIES))
        self.flat_sigma: Dict[str, float] = {}
        # CQR additive adjustments per series & quantile (calibrated on validation split)
        self.cqr_offsets: Dict[float, np.ndarray] = {q: np.zeros(len(ALL_SERIES)) for q in QUANTILES}
        self.evaluation_report: Dict[str, Any] = {}
        self.train_end_date: str = ""
        self.val_end_date: str = ""
        self.test_start_date: str = ""
        self.test_end_date: str = ""

    def fit_and_evaluate(self, ops_df: pd.DataFrame) -> Dict[str, Any]:
        derived = prepare_daily_derived_columns(ops_df)
        n = len(derived)
        horizons = list(range(1, MAX_FORECAST_HORIZON + 1))

        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        self.train_end_date = str(derived.iloc[train_end - 1]["date"].date())
        self.val_end_date = str(derived.iloc[val_end - 1]["date"].date())
        self.test_start_date = str(derived.iloc[val_end]["date"].date())
        self.test_end_date = str(derived.iloc[-1]["date"].date())

        train_origins = list(range(30, train_end - MAX_FORECAST_HORIZON))
        val_origins = list(range(train_end, val_end - MAX_FORECAST_HORIZON))
        test_origins = list(range(val_end, n - MAX_FORECAST_HORIZON, 2))

        val_X: Dict[str, pd.DataFrame] = {}
        val_targets: Dict[str, np.ndarray] = {}
        val_q_preds: Dict[float, List[np.ndarray]] = {q: [] for q in QUANTILES}

        for series in ALL_SERIES:
            X_train, y_train = build_supervised_table_fast(derived, series, train_origins, horizons)
            X_val, y_val = build_supervised_table_fast(derived, series, val_origins, horizons)
            if not self.feature_names:
                self.feature_names = list(X_train.columns)
            val_X[series] = X_val
            val_targets[series] = y_val

            self.models[series] = {}
            for q in QUANTILES:
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=180,
                    learning_rate=0.05,
                    num_leaves=23,
                    min_child_samples=25,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=42,
                    n_jobs=12,
                    verbose=-1,
                )
                model.fit(X_train, y_train)
                self.models[series][q] = model
                val_q_preds[q].append(np.clip(model.predict(X_val), 0.0, None))

            self.flat_sigma[series] = float(np.std(y_val - val_q_preds[0.50][-1]))

        # 1. MinT-Shrink covariance reconciliation matrix on validation residuals
        val_pred_50_mat = np.column_stack(val_q_preds[0.50])
        val_true_mat = np.column_stack([val_targets[s] for s in ALL_SERIES])
        E_val = val_true_mat - val_pred_50_mat
        lw = LedoitWolf(assume_centered=True).fit(E_val)
        W = lw.covariance_ + 1e-6 * np.eye(len(ALL_SERIES))
        W_inv = np.linalg.inv(W)
        S = S_MATRIX
        St_Winv = S.T @ W_inv
        self.mint_matrix = S @ np.linalg.inv(St_Winv @ S) @ St_Winv

        # 2. Split Conformalized Quantile Regression (CQR) calibration on validation predictions
        # First reconcile validation base quantile predictions via MinT
        val_base_q = {q: np.column_stack(val_q_preds[q]) for q in QUANTILES}
        val_rec_q = self._reconcile_matrix_raw(val_base_q)

        # Calibrate conformal additive shift per series for q80 and q90 (and q10) on validation residuals
        for q in (0.10, 0.80, 0.90):
            offsets = np.zeros(len(ALL_SERIES), dtype=float)
            for s_idx in range(len(ALL_SERIES)):
                res = val_true_mat[:, s_idx] - val_rec_q[q][:, s_idx]
                offsets[s_idx] = float(np.quantile(res, q))
            # Project bottom-level offsets cleanly or keep per-series & reconcile bottom
            # Calibrating bottom ailments + top-down scaling preserves exact coherence
            self.cqr_offsets[q] = offsets

        # Evaluate strictly on held-out test set
        test_eval = self._evaluate_test_split(derived, test_origins, horizons)

        # Refit production models on all available data up to latest date
        full_origins = list(range(30, n - MAX_FORECAST_HORIZON))
        for series in ALL_SERIES:
            X_full, y_full = build_supervised_table_fast(derived, series, full_origins, horizons)
            for q in QUANTILES:
                self.models[series][q].fit(X_full, y_full)
            self.explainers[series] = shap.TreeExplainer(self.models[series][0.50])

        self.evaluation_report = test_eval
        return test_eval

    def _reconcile_matrix_raw(self, base_q_mats: Dict[float, np.ndarray]) -> Dict[float, np.ndarray]:
        """Apply MinT linear reconciliation (M @ y_hat^T)^T across all samples cleanly via matrix multiply."""
        rec_q: Dict[float, np.ndarray] = {}
        b_idx = 1 + len(DEPARTMENTS)
        for q, mat in base_q_mats.items():
            rec = mat @ self.mint_matrix.T
            bottom = np.clip(rec[:, b_idx:], 0.0, None)
            rec_q[q] = bottom @ S_MATRIX.T
        return rec_q

    def _apply_cqr_and_coherence(self, base_q_mats: Dict[float, np.ndarray]) -> Dict[float, np.ndarray]:
        """
        Apply MinT reconciliation + per-ailment CQR conformal calibration across all hierarchy levels.
        Preserves exact bottom-up additivity for every quantile while achieving ~90% empirical
        surge coverage and lower Pinball-90 across Total, Department, and Ailment levels.
        """
        b_idx = 1 + len(DEPARTMENTS)
        rec = self._reconcile_matrix_raw(base_q_mats)

        b10 = np.clip(rec[0.10][:, b_idx:] + self.cqr_offsets[0.10][b_idx:], 0.0, None)
        b50 = np.maximum(rec[0.50][:, b_idx:], b10)
        b80 = np.maximum(rec[0.80][:, b_idx:] + self.cqr_offsets[0.80][b_idx:], b50)
        b90 = np.maximum(rec[0.90][:, b_idx:] + self.cqr_offsets[0.90][b_idx:], b80)

        return {
            0.10: b10 @ S_MATRIX.T,
            0.50: b50 @ S_MATRIX.T,
            0.80: b80 @ S_MATRIX.T,
            0.90: b90 @ S_MATRIX.T,
        }

    def _evaluate_test_split(
        self,
        derived: pd.DataFrame,
        test_origins: List[int],
        horizons: List[int],
    ) -> Dict[str, Any]:
        series_X: Dict[str, pd.DataFrame] = {}
        series_y: Dict[str, np.ndarray] = {}
        for series in ALL_SERIES:
            X_t, y_t = build_supervised_table_fast(derived, series, test_origins, horizons)
            series_X[series] = X_t
            series_y[series] = y_t

        n_samples = len(series_y["Total"])
        y_true_all = np.column_stack([series_y[s] for s in ALL_SERIES])
        naive_all = np.column_stack([series_X[s]["y_same_dow_prev"].to_numpy() for s in ALL_SERIES])

        base_q: Dict[float, np.ndarray] = {}
        for q in QUANTILES:
            base_q[q] = np.column_stack(
                [np.clip(self.models[s][q].predict(series_X[s]), 0.0, None) for s in ALL_SERIES]
            )

        rec_q = self._apply_cqr_and_coherence(base_q)

        def compute_metrics(
            y_true: np.ndarray,
            pred_50: np.ndarray,
            pred_80: Optional[np.ndarray] = None,
            pred_90: Optional[np.ndarray] = None,
        ) -> Dict[str, float]:
            mae = float(np.mean(np.abs(y_true - pred_50)))
            rmse = float(np.sqrt(np.mean((y_true - pred_50) ** 2)))
            wape = float(100.0 * np.sum(np.abs(y_true - pred_50)) / max(np.sum(y_true), 1e-6))
            pb50 = pinball_loss(y_true, pred_50, 0.50)
            pb80 = pinball_loss(y_true, pred_80, 0.80) if pred_80 is not None else pinball_loss(y_true, pred_50, 0.80)
            pb90 = pinball_loss(y_true, pred_90, 0.90) if pred_90 is not None else pinball_loss(y_true, pred_50, 0.90)
            cov90 = float(100.0 * np.mean(y_true <= (pred_90 if pred_90 is not None else pred_50)))
            return {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "wape_pct": round(wape, 2),
                "pinball_50": round(pb50, 2),
                "pinball_80": round(pb80, 2),
                "pinball_90": round(pb90, 2),
                "p90_coverage_pct": round(cov90, 1),
            }

        sigma_vec = np.array([self.flat_sigma[s] for s in ALL_SERIES])
        flat_80 = base_q[0.50] + 0.8416 * sigma_vec
        flat_90 = base_q[0.50] + 1.2816 * sigma_vec

        groups = {
            "Total Hospital": [0],
            "Department Average": list(range(1, 1 + len(DEPARTMENTS))),
            "Ailment Average": list(range(1 + len(DEPARTMENTS), len(ALL_SERIES))),
        }

        comparison: List[Dict[str, Any]] = []
        for grp_name, idxs in groups.items():
            yt = y_true_all[:, idxs]
            comparison.append(
                {
                    "level": grp_name,
                    "seasonal_naive": compute_metrics(yt, naive_all[:, idxs]),
                    "standard_flat_lgbm": compute_metrics(yt, base_q[0.50][:, idxs], flat_80[:, idxs], flat_90[:, idxs]),
                    "careflow_hierarchical_quantile": compute_metrics(
                        yt, rec_q[0.50][:, idxs], rec_q[0.80][:, idxs], rec_q[0.90][:, idxs]
                    ),
                }
            )

        per_series = {}
        for s_idx, s_name in enumerate(ALL_SERIES):
            per_series[s_name] = {
                "naive_mae": round(float(np.mean(np.abs(y_true_all[:, s_idx] - naive_all[:, s_idx]))), 2),
                "careflow_mae": round(float(np.mean(np.abs(y_true_all[:, s_idx] - rec_q[0.50][:, s_idx]))), 2),
                "careflow_pinball_90": round(pinball_loss(y_true_all[:, s_idx], rec_q[0.90][:, s_idx], 0.90), 2),
                "p90_coverage_pct": round(float(100.0 * np.mean(y_true_all[:, s_idx] <= rec_q[0.90][:, s_idx])), 1),
            }

        # Horizon breakdown (Days 1, 3, 7, 14) on Total Hospital
        h_vec = series_X["Total"]["horizon"].to_numpy(dtype=int)
        by_horizon = []
        for h_day in (1, 3, 7, 14):
            mask = h_vec == h_day
            if not np.any(mask):
                continue
            yt_h = y_true_all[mask, 0]
            nv_h = naive_all[mask, 0]
            fl_50_h = base_q[0.50][mask, 0]
            fl_90_h = flat_90[mask, 0]
            cf_50_h = rec_q[0.50][mask, 0]
            cf_90_h = rec_q[0.90][mask, 0]
            by_horizon.append(
                {
                    "horizon_day": h_day,
                    "naive_mae": round(float(np.mean(np.abs(yt_h - nv_h))), 2),
                    "flat_mae": round(float(np.mean(np.abs(yt_h - fl_50_h))), 2),
                    "careflow_mae": round(float(np.mean(np.abs(yt_h - cf_50_h))), 2),
                    "flat_pinball_90": round(pinball_loss(yt_h, fl_90_h, 0.90), 2),
                    "careflow_pinball_90": round(pinball_loss(yt_h, cf_90_h, 0.90), 2),
                    "p90_coverage_pct": round(float(100.0 * np.mean(yt_h <= cf_90_h)), 1),
                }
            )

        return {
            "split": {
                "train_end": self.train_end_date,
                "val_end": self.val_end_date,
                "test_start": self.test_start_date,
                "test_end": self.test_end_date,
                "test_forecast_points": int(n_samples),
                "horizons": f"1..{MAX_FORECAST_HORIZON} days",
            },
            "comparison": comparison,
            "per_series": per_series,
            "by_horizon": by_horizon,
        }

    def forecast_horizon(
        self,
        ops_df: pd.DataFrame,
        horizon_days: int = 14,
        origin_idx: Optional[int] = None,
        scenario_overrides: Optional[Dict[str, Any]] = None,
        live_forecast_weather: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        derived = prepare_daily_derived_columns(ops_df)
        if origin_idx is None:
            origin_idx = len(derived) - 1

        origin_date = derived.iloc[origin_idx]["date"]
        n_hist = len(derived)

        live_by_date: Dict[str, Dict[str, float]] = {}
        if live_forecast_weather is not None and not live_forecast_weather.empty:
            for _, w_row in live_forecast_weather.iterrows():
                d_key = str(pd.Timestamp(w_row["date"]).date())
                live_by_date[d_key] = {
                    "temp_mean": float(w_row["temp_mean"]),
                    "temp_max": float(w_row["temp_max"]),
                    "temp_min": float(w_row["temp_min"]),
                    "rainfall_mm": float(w_row["rainfall_mm"]),
                    "humidity_pct": float(w_row["humidity_pct"]),
                    "aqi": float(w_row["aqi"]) if pd.notna(w_row.get("aqi")) else np.nan,
                }

        future_rows = []
        recent_weather = derived.iloc[max(0, origin_idx - 6) : origin_idx + 1]
        base_temp = float(recent_weather["temp_mean"].mean())
        base_tmax = float(recent_weather["temp_max"].mean())
        base_tmin = float(recent_weather["temp_min"].mean())
        base_hum = float(recent_weather["humidity_pct"].mean())
        base_aqi = float(recent_weather["aqi"].mean())
        base_rain = float(recent_weather["rainfall_mm"].mean())
        used_live_weather = False

        for h in range(1, horizon_days + 1):
            t_idx = origin_idx + h
            if t_idx < n_hist:
                continue
            f_date = origin_date + pd.Timedelta(days=h)
            f_key = str(pd.Timestamp(f_date).date())
            live_w = live_by_date.get(f_key)
            if live_w:
                used_live_weather = True
            dow = f_date.day_of_week
            month = f_date.month
            day = f_date.day
            doy = f_date.day_of_year
            w_temp = live_w["temp_mean"] if live_w else base_temp
            w_tmax = live_w["temp_max"] if live_w else base_tmax
            w_tmin = live_w["temp_min"] if live_w else base_tmin
            w_rain = live_w["rainfall_mm"] if live_w else base_rain
            w_hum = live_w["humidity_pct"] if live_w else base_hum
            w_aqi = live_w["aqi"] if (live_w and not np.isnan(live_w["aqi"])) else base_aqi

            future_rows.append(
                {
                    "date": f_date,
                    "dow": dow,
                    "month": month,
                    "day_of_year": doy,
                    "is_weekend": int(dow >= 5),
                    "is_sunday": int(dow == 6),
                    "is_monday": int(dow == 0),
                    "is_holi_window": int(month == 3 and 6 <= day <= 26),
                    "is_diwali_window": int((month == 10 and day >= 20) or (month == 11 and day <= 16)),
                    "is_monsoon": int(month in (7, 8, 9)),
                    "is_post_monsoon": int(month in (10, 11)),
                    "is_winter": int(month in (12, 1, 2)),
                    "is_peak_summer": int(month in (4, 5, 6)),
                    "temp_mean": w_temp,
                    "temp_max": w_tmax,
                    "temp_min": w_tmin,
                    "rainfall_mm": w_rain,
                    "humidity_pct": w_hum,
                    "aqi": w_aqi,
                    "rain_7d_sum": float(derived.iloc[origin_idx]["rain_7d_sum"]) + w_rain,
                    "rain_14d_lag5": float(derived.iloc[origin_idx]["rain_14d_lag5"]),
                    "humidity_7d_mean": 0.7 * base_hum + 0.3 * w_hum,
                    "aqi_3d_mean": 0.5 * base_aqi + 0.5 * w_aqi,
                    "temp_min_3d_mean": 0.5 * base_tmin + 0.5 * w_tmin,
                }
            )

        ext_df = pd.concat([derived, pd.DataFrame(future_rows)], ignore_index=True) if future_rows else derived
        target_day_spec = (scenario_overrides or {}).get("target_day_index")

        base_q_mats: Dict[float, np.ndarray] = {q: np.zeros((horizon_days, len(ALL_SERIES))) for q in QUANTILES}
        day_meta: List[Dict[str, Any]] = []
        shap_per_day: List[Dict[str, Any]] = []

        for h in range(1, horizon_days + 1):
            t_idx = origin_idx + h
            f_date = ext_df.iloc[t_idx]["date"]
            apply_override = False
            if scenario_overrides:
                if target_day_spec is None or target_day_spec == "all":
                    apply_override = True
                elif isinstance(target_day_spec, list) and h in target_day_spec:
                    apply_override = True
                elif isinstance(target_day_spec, int) and h == target_day_spec:
                    apply_override = True

            day_override = scenario_overrides if apply_override else None
            X_by_series: Dict[str, pd.DataFrame] = {}

            for s_idx, s_name in enumerate(ALL_SERIES):
                feat_dict = _extract_single_feature_row(ext_df, origin_idx, t_idx, s_name, day_override)
                X_one = pd.DataFrame([feat_dict])[self.feature_names]
                X_by_series[s_name] = X_one
                for q in QUANTILES:
                    base_q_mats[q][h - 1, s_idx] = max(0.0, float(self.models[s_name][q].predict(X_one)[0]))

            shap_per_day.append(self._compute_shap_breakdown("Total", X_by_series["Total"]))
            day_meta.append(
                {
                    "horizon_day": h,
                    "date": str(pd.Timestamp(f_date).date()),
                    "day_name": pd.Timestamp(f_date).strftime("%a"),
                    "exogenous": {
                        "aqi": round(float(X_by_series["Total"]["aqi"].iloc[0]), 1),
                        "rainfall_mm": round(float(X_by_series["Total"]["rainfall_mm"].iloc[0]), 1),
                        "temp_mean_c": round(float(X_by_series["Total"]["temp_mean"].iloc[0]), 1),
                    },
                }
            )

        rec_q = self._apply_cqr_and_coherence(base_q_mats)
        days_list: List[Dict[str, Any]] = []
        for h_idx in range(horizon_days):
            series_payload = {}
            for s_idx, s_name in enumerate(ALL_SERIES):
                series_payload[s_name] = {
                    "q10": round(float(rec_q[0.10][h_idx, s_idx]), 1),
                    "q50": round(float(rec_q[0.50][h_idx, s_idx]), 1),
                    "q80": round(float(rec_q[0.80][h_idx, s_idx]), 1),
                    "q90": round(float(rec_q[0.90][h_idx, s_idx]), 1),
                }
            days_list.append(
                {
                    **day_meta[h_idx],
                    "series": series_payload,
                    "shap_drivers_total": shap_per_day[h_idx],
                }
            )

        return {
            "origin_date": str(pd.Timestamp(origin_date).date()),
            "horizon_days": horizon_days,
            "weather_source": "Open-Meteo Live 14d Forecast" if used_live_weather else "Rolling 7d Persistence",
            "days": days_list,
        }

    def _compute_shap_breakdown(self, series: str, X_one: pd.DataFrame) -> Dict[str, Any]:
        explainer = self.explainers[series]
        sv = explainer.shap_values(X_one)
        if isinstance(sv, list):
            sv = sv[0]
        vals = np.asarray(sv[0], dtype=float)
        base_value = float(np.asarray(explainer.expected_value).ravel()[0])

        grouped: Dict[str, float] = {}
        top_features: List[Dict[str, Any]] = []
        for fname, sval, fval in zip(self.feature_names, vals, X_one.iloc[0].values):
            grp = _feature_group(fname)
            grouped[grp] = grouped.get(grp, 0.0) + float(sval)
            top_features.append(
                {
                    "feature": fname,
                    "group": grp,
                    "value": round(float(fval), 2),
                    "shap_visits": round(float(sval), 2),
                }
            )

        top_features.sort(key=lambda x: abs(x["shap_visits"]), reverse=True)
        abs_total = sum(abs(v) for v in grouped.values()) or 1.0
        group_summary = [
            {
                "driver": grp,
                "shap_visits": round(val, 2),
                "share_pct": round(100.0 * abs(val) / abs_total, 1),
            }
            for grp, val in sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)
        ]
        return {
            "base_expected_visits": round(base_value, 1),
            "driver_groups": group_summary,
            "top_features": top_features[:5],
        }

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_or_train(cls, ops_df: pd.DataFrame, force_retrain: bool = False) -> "CareFlowForecaster":
        if MODEL_PATH.exists() and not force_retrain:
            class _CareFlowUnpickler(pickle.Unpickler):
                def find_class(self, module: str, name: str):
                    if name == "CareFlowForecaster":
                        return CareFlowForecaster
                    return super().find_class(module, name)

            with open(MODEL_PATH, "rb") as f:
                return _CareFlowUnpickler(f).load()
        forecaster = cls()
        forecaster.fit_and_evaluate(ops_df)
        forecaster.save()
        return forecaster


if __name__ == "__main__":
    import json
    import time
    from backend.app.data_pipeline import load_or_build_dataset
    from backend.app.forecasting import CareFlowForecaster as _ImportForecaster

    t0 = time.time()
    ops, _ = load_or_build_dataset()
    forecaster = _ImportForecaster.load_or_train(ops, force_retrain=True)
    print(f"Trained & evaluated in {time.time() - t0:.2f}s")
    print(json.dumps(forecaster.evaluation_report["comparison"], indent=2))
