"""
utils.py
========

Common utilities for the Aditya-L1 Solar Flare Detection Pipeline.

Contains only generic helper functions shared by multiple modules.

Functions
---------
smooth_signal()
rolling_background()
estimate_noise()
compute_derivative()
normalize_signal()
calculate_duration()
find_quality_overlap()

Part 1:
Signal processing + statistics
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Dict, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Signal Processing
# =============================================================================

def smooth_signal(
    series: pd.Series,
    window: int = 11,
    center: bool = True,
) -> pd.Series:
    """
    Simple moving average smoothing.

    Used to suppress Poisson noise before flare detection.

    Parameters
    ----------
    series : pandas.Series
    window : int
    center : bool

    Returns
    -------
    pandas.Series
    """
    window = max(1, int(window))

    return (
        series
        .rolling(window=window,
                 min_periods=1,
                 center=center)
        .mean()
    )


# =============================================================================
# Rolling Background
# =============================================================================

def rolling_background(
    series: pd.Series,
    window_sec: int,
    percentile: float = 20,
    cadence_sec: int = 1,
) -> pd.Series:
    """
    Robust flare-resistant rolling background.

    Uses a low percentile instead of the mean so large
    flares don't bias the estimated background.

    Parameters
    ----------
    series
    window_sec
    percentile
    cadence_sec

    Returns
    -------
    pandas.Series
    """

    win = max(1, int(window_sec / cadence_sec))

    return (
        series
        .rolling(win, min_periods=1)
        .quantile(percentile / 100.0)
    )


# =============================================================================
# Robust Noise Estimate
# =============================================================================

def estimate_noise(
    series: pd.Series,
    method: str = "mad",
) -> float:
    """
    Estimate local noise.

    Methods
    -------
    mad  : Median Absolute Deviation (recommended)
    std  : Standard deviation

    Returns
    -------
    float
    """

    values = series.dropna().to_numpy(dtype=float)

    if len(values) < 3:
        return 0.0

    if method.lower() == "std":
        return float(np.std(values))

    median = np.median(values)

    mad = np.median(np.abs(values - median))

    sigma = 1.4826 * mad

    return float(max(sigma, 1e-6))


# =============================================================================
# Derivative
# =============================================================================

def compute_derivative(
    series: pd.Series,
) -> pd.Series:
    """
    First derivative.

    Used for:

    - HXR impulsive detection
    - Neupert correlation
    - Rise-rate estimation
    """

    return (
        series
        .diff()
        .fillna(0.0)
    )


# =============================================================================
# Normalization
# =============================================================================

def normalize_signal(
    series: pd.Series,
) -> pd.Series:
    """
    Min-max normalization.

    Range:
        0 → 1
    """

    minimum = float(series.min())
    maximum = float(series.max())

    if maximum <= minimum:
        return pd.Series(
            np.zeros(len(series)),
            index=series.index,
        )

    return (
        (series - minimum)
        / (maximum - minimum)
    )


# =============================================================================
# Time Utilities
# =============================================================================

def calculate_duration(
    start: datetime,
    end: datetime,
) -> float:
    """
    Duration in seconds.
    """

    return max(
        0.0,
        (end - start).total_seconds(),
    )


# =============================================================================
# Quality Flag
# =============================================================================

def find_quality_overlap(
    start: datetime,
    end: datetime,
    quality_df: Optional[pd.DataFrame],
) -> bool:
    """
    Returns True if any bad-quality samples occur
    between start and end.

    Required columns
    ----------------
    utc_time
    quality_flag
    """

    if quality_df is None:
        return False

    if quality_df.empty:
        return False

    bad = quality_df[
        quality_df["quality_flag"] != "good"
    ]

    if bad.empty:
        return False

    return bool(
        (
            (bad["utc_time"] >= start)
            &
            (bad["utc_time"] <= end)
        ).any()
    )
# =============================================================================
# Peak Detection
# =============================================================================

def detect_local_peaks(
    series: pd.Series,
    prominence: float = None,
    width: int = 3,
) -> np.ndarray:
    """
    Detect significant local peaks.

    Returns
    -------
    numpy.ndarray
        Indices of detected peaks.
    """

    try:
        from scipy.signal import find_peaks

        values = series.to_numpy(dtype=float)

        if len(values) < 5:
            return np.array([], dtype=int)

        if prominence is None:
            amp = values.max() - np.percentile(values, 20)
            prominence = max(amp * 0.10, 5)

        peaks, _ = find_peaks(
            values,
            prominence=prominence,
            width=width,
        )

        return peaks

    except Exception:
        return np.array([], dtype=int)


# =============================================================================
# Valley Detection
# =============================================================================

def find_valley(
    series: pd.Series,
    start_idx: int,
    end_idx: int,
):
    """
    Find minimum value between two peaks.

    Used to split merged flares.
    """

    if end_idx <= start_idx + 1:
        return None

    segment = series.iloc[start_idx:end_idx + 1]

    if segment.empty:
        return None

    return segment.idxmin()


# =============================================================================
# Merge Nearby Peaks
# =============================================================================

def merge_nearby_peaks(
    peaks,
    peak_times,
    window_sec: float,
):
    """
    Merge peaks closer than window_sec.

    Parameters
    ----------
    peaks
        Peak indices.

    peak_times
        Datetime list corresponding to peaks.

    window_sec
        Merge threshold.

    Returns
    -------
    list
    """

    if len(peaks) <= 1:
        return list(peaks)

    merged = [peaks[0]]

    last_time = peak_times[0]

    for p, t in zip(peaks[1:], peak_times[1:]):

        gap = (t - last_time).total_seconds()

        if gap > window_sec:
            merged.append(p)
            last_time = t

    return merged


# =============================================================================
# Persistence Filter
# =============================================================================

def persistence_filter(
    candidates,
    min_duration_sec,
):
    """
    Remove extremely short events.
    """

    output = []

    for event in candidates:

        duration = calculate_duration(
            event["start_time"],
            event["end_time"],
        )

        if duration >= min_duration_sec:
            output.append(event)

    return output


# =============================================================================
# Count Sub Peaks
# =============================================================================

def find_subpeaks(
    series: pd.Series,
) -> int:
    """
    Count meaningful peaks inside one flare.

    Returns
    -------
    int
    """

    peaks = detect_local_peaks(series)

    return max(1, len(peaks))


# =============================================================================
# Nearest Timestamp
# =============================================================================

def nearest_index(
    time_series: pd.Series,
    target,
):
    """
    Find nearest timestamp index.
    """

    return (time_series - target).abs().idxmin()


# =============================================================================
# Safe Slice
# =============================================================================

def time_slice(
    df: pd.DataFrame,
    start,
    end,
):
    """
    Slice dataframe by UTC time.
    """

    return df[
        (df["utc_time"] >= start)
        &
        (df["utc_time"] <= end)
    ]


# =============================================================================
# Robust Mean
# =============================================================================

def robust_mean(
    series: pd.Series,
    low=5,
    high=95,
):
    """
    Mean after clipping extreme values.
    """

    values = series.dropna()

    if values.empty:
        return 0.0

    lo = np.percentile(values, low)
    hi = np.percentile(values, high)

    values = values.clip(lo, hi)

    return float(values.mean())


# =============================================================================
# Signal-to-Noise Ratio
# =============================================================================

def signal_to_noise(
    signal,
    background,
    noise,
):
    """
    Compute signal-to-noise ratio.
    """

    if noise <= 0:
        return 0

    return (signal - background) / noise


# =============================================================================
# Event Confidence
# =============================================================================

def confidence_score(
    snr,
    detectors=1,
    neupert=None,
):
    """
    Simple confidence estimator.

    Range
    -----
    0 → 1
    """

    score = min(0.5, snr / 20)

    score += min(detectors * 0.15, 0.30)

    if neupert is not None:
        score += 0.20 * neupert

    return float(np.clip(score, 0, 1))


# =============================================================================
# Exported Functions
# =============================================================================

__all__ = [
    "smooth_signal",
    "rolling_background",
    "estimate_noise",
    "compute_derivative",
    "normalize_signal",
    "calculate_duration",
    "find_quality_overlap",
    "detect_local_peaks",
    "find_valley",
    "merge_nearby_peaks",
    "persistence_filter",
    "find_subpeaks",
    "nearest_index",
    "time_slice",
    "robust_mean",
    "signal_to_noise",
    "confidence_score",
]