"""Systolic peak detection for pulse waves.

``find_peaks`` is the prominence + refractory detector ported from
``hrv/peaks.js``. ``peak_times`` adds optional parabolic sub-sample
interpolation, which materially improves inter-beat-interval and peak-timing
accuracy at 30 fps (a quarter-sample error at 30 fps is ~8 ms -- comparable to
the RMSSD differences we are trying to measure, so this matters for HRV).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks as _sp_find_peaks


def find_peaks(x, fs, min_bpm: float = 40, max_bpm: float = 200,
               prominence: float = 0.3):
    """Systolic peaks: local maxima above a relative height threshold with a
    refractory (minimum-distance) constraint from the maximum plausible HR.

    Uses ``scipy.signal.find_peaks`` (height + distance), which keeps the tallest
    peak within each refractory window and handles plateaus robustly -- the same
    intent as the original hand-rolled detector, but sturdier on real signals.
    Returns sample indices.
    """
    x = np.asarray(x, float)
    if x.size < 3:
        return np.array([], int)
    min_dist = max(1, int(round(fs * 60 / max_bpm)))
    m = x.mean()
    thr = m + prominence * (x.max() - m)
    idx, _ = _sp_find_peaks(x, height=thr, distance=min_dist)
    return idx.astype(int)


def _parabolic(x, i: int) -> float:
    """Sub-sample peak location by parabolic interpolation of (i-1, i, i+1)."""
    if i <= 0 or i >= x.size - 1:
        return float(i)
    a, b, c = x[i - 1], x[i], x[i + 1]
    denom = a - 2 * b + c
    if denom == 0:
        return float(i)
    return i + 0.5 * (a - c) / denom


def peak_times(x, peaks, fs, interpolate: bool = True):
    """Peak times in seconds. With ``interpolate=True`` each peak is refined to
    sub-sample resolution before converting to time."""
    x = np.asarray(x, float)
    peaks = np.asarray(peaks, int)
    if peaks.size == 0:
        return np.array([])
    if interpolate:
        pos = np.array([_parabolic(x, int(i)) for i in peaks])
    else:
        pos = peaks.astype(float)
    return pos / fs
