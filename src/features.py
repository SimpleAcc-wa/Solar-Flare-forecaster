from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


FEATURE_COLUMNS = [
    "soft_xray",
    "hard_xray",
    "soft_smooth",
    "hard_smooth",
    "soft_slope",
    "hard_slope",
    "soft_accel",
    "hard_accel",
    "hardness_ratio",
    "xray_correlation",
    "peak_pressure",
]


def build_features(aligned: pd.DataFrame) -> pd.DataFrame:
    if aligned.empty:
        return pd.DataFrame(columns=["timestamp", *FEATURE_COLUMNS])

    df = aligned.copy().sort_values("timestamp").reset_index(drop=True)
    for col in ("soft_xray", "hard_xray"):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].interpolate(limit_direction="both").fillna(0.0)
        df[col] = df[col].clip(lower=0.0)

    df["soft_smooth"] = df["soft_xray"].rolling(5, min_periods=1).median()
    df["hard_smooth"] = df["hard_xray"].rolling(5, min_periods=1).median()
    df["soft_slope"] = df["soft_smooth"].diff().fillna(0.0)
    df["hard_slope"] = df["hard_smooth"].diff().fillna(0.0)
    df["soft_accel"] = df["soft_slope"].diff().fillna(0.0)
    df["hard_accel"] = df["hard_slope"].diff().fillna(0.0)
    df["hardness_ratio"] = df["hard_smooth"] / (df["soft_smooth"].abs() + 1e-9)
    df["xray_correlation"] = (
        df["soft_smooth"].rolling(15, min_periods=3).corr(df["hard_smooth"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    df["peak_pressure"] = _peak_pressure(df["soft_smooth"].to_numpy(), df["hard_smooth"].to_numpy())
    return df[["timestamp", *FEATURE_COLUMNS]].replace([np.inf, -np.inf], 0.0).fillna(0.0)


def make_physics_labels(features: pd.DataFrame) -> pd.DataFrame:
    df = features.copy()
    if df.empty:
        df["flare_occurrence"] = []
        df["flare_class"] = []
        df["time_to_flare_min"] = []
        return df

    soft_z = _robust_z(df["soft_smooth"])
    hard_z = _robust_z(df["hard_smooth"])
    growth_z = _robust_z(df["soft_slope"].clip(lower=0) + df["hard_slope"].clip(lower=0))
    score = 0.45 * soft_z + 0.25 * hard_z + 0.2 * growth_z + 0.1 * _robust_z(df["hardness_ratio"])
    df["flare_occurrence"] = (score > 2.5).astype(int)
    df["flare_class"] = pd.cut(score, [-np.inf, 2.5, 4.0, 6.0, np.inf], labels=[0, 1, 2, 3]).astype(int)
    df["time_to_flare_min"] = _time_to_next_event(df["flare_occurrence"].to_numpy())
    return df


def summarize_risk(features: pd.DataFrame) -> dict[str, float | str | dict[str, float]]:
    if features.empty:
        return {
            "risk": "No Data",
            "occurrence_probability": 0.0,
            "likely_class": "Unknown",
            "confidence": 0.0,
            "time_window": "Upload data",
            "class_probabilities": {"C": 0.0, "M": 0.0, "X": 0.0},
        }
    labels = make_physics_labels(features)
    tail = labels.tail(min(60, len(labels)))
    score = float(
        np.clip(
            0.5 * _robust_z(tail["soft_smooth"]).iloc[-1]
            + 0.2 * _robust_z(tail["hard_smooth"]).iloc[-1]
            + 0.2 * _robust_z(tail["soft_slope"].clip(lower=0)).iloc[-1]
            + 0.1 * _robust_z(tail["hardness_ratio"]).iloc[-1],
            0,
            8,
        )
    )
    occurrence = float(1.0 / (1.0 + np.exp(-(score - 2.0))))
    c_prob = float(np.clip(0.55 + 0.25 * occurrence, 0, 0.95))
    m_prob = float(np.clip((occurrence - 0.35) / 0.65, 0, 0.92))
    x_prob = float(np.clip((occurrence - 0.7) / 0.3, 0, 0.85))
    likely = "X-Class" if x_prob > 0.45 else "M-Class" if m_prob > 0.35 else "C-Class"
    risk = "High Risk" if occurrence >= 0.68 else "Moderate Risk" if occurrence >= 0.38 else "Low Risk"
    window = "0-2 hours" if occurrence >= 0.75 else "2-6 hours" if occurrence >= 0.45 else "6+ hours"
    return {
        "risk": risk,
        "occurrence_probability": round(occurrence * 100, 1),
        "likely_class": likely,
        "confidence": round(max(c_prob, m_prob, x_prob) * 100, 1),
        "time_window": window,
        "class_probabilities": {"C": round(c_prob * 100, 1), "M": round(m_prob * 100, 1), "X": round(x_prob * 100, 1)},
    }


def _peak_pressure(soft: np.ndarray, hard: np.ndarray) -> np.ndarray:
    pressure = np.zeros_like(soft, dtype=float)
    for values in (soft, hard):
        if len(values) < 3:
            continue
        peaks, props = find_peaks(values, prominence=max(float(np.nanstd(values)), 1e-9))
        pressure[peaks] += props.get("prominences", np.ones(len(peaks)))
    if pressure.max() > 0:
        pressure = pressure / pressure.max()
    return pressure


def _robust_z(values: pd.Series) -> pd.Series:
    values = pd.Series(values, dtype=float)
    median = values.median()
    mad = (values - median).abs().median()
    return ((values - median) / (1.4826 * mad + 1e-9)).clip(-10, 10).fillna(0.0)


def _time_to_next_event(events: np.ndarray) -> np.ndarray:
    result = np.full(len(events), 999.0)
    next_idx: int | None = None
    for idx in range(len(events) - 1, -1, -1):
        if events[idx] == 1:
            next_idx = idx
        if next_idx is not None:
            result[idx] = max(0, next_idx - idx)
    return result

