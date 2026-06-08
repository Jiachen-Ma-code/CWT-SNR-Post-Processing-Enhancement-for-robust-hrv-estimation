"""Agreement / error metrics for HR, IBI, peak timing, and HRV.

For digital-health applications, agreement (Bland-Altman bias + limits of agreement,
Lin's concordance) is reported alongside error (MAE / RMSE) and correlation.
"""
from __future__ import annotations

import numpy as np


def _pair(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def mae(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.mean(np.abs(a - b))) if a.size else np.nan


def rmse(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if a.size else np.nan


def pearson(a, b) -> float:
    a, b = _pair(a, b)
    if a.size < 2:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else np.nan


def ccc(a, b) -> float:
    """Lin's concordance correlation coefficient (agreement, not just linear fit)."""
    a, b = _pair(a, b)
    if a.size < 2:
        return np.nan
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    den = a.var() + b.var() + (a.mean() - b.mean()) ** 2
    return float(2 * cov / den) if den > 0 else np.nan


def bland_altman(a, b) -> dict:
    """Bias and 95% limits of agreement of ``a - b``."""
    a, b = _pair(a, b)
    diff = a - b
    if diff.size == 0:
        return dict(bias=np.nan, sd=np.nan, loa_low=np.nan, loa_high=np.nan, n=0)
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else np.nan
    return dict(bias=bias, sd=sd, loa_low=bias - 1.96 * sd,
                loa_high=bias + 1.96 * sd, n=int(diff.size))


def peak_timing_error(est_times, ref_times, tol: float = 0.25) -> dict:
    """Greedy nearest-neighbour beat matching within ``tol`` seconds.

    Returns mean absolute timing error (ms) over matched beats and detection
    precision/recall/F1 (a beat is a true positive if matched within ``tol``).
    """
    est = np.asarray(est_times, float)
    ref = np.asarray(ref_times, float)
    if est.size == 0 or ref.size == 0:
        return dict(timing_mae_ms=np.nan, f1=0.0, precision=0.0, recall=0.0,
                    tp=0, fp=int(est.size), fn=int(ref.size))
    used = np.zeros(ref.size, bool)
    errs = []
    tp = 0
    for e in est:
        j = int(np.argmin(np.abs(ref - e)))
        if not used[j] and abs(ref[j] - e) <= tol:
            used[j] = True
            tp += 1
            errs.append(abs(ref[j] - e) * 1000.0)
    fp, fn = int(est.size - tp), int(ref.size - tp)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(timing_mae_ms=float(np.mean(errs)) if errs else np.nan,
                f1=float(f1), precision=float(prec), recall=float(rec),
                tp=tp, fp=fp, fn=fn)


def instantaneous_hr_mae(est_times, ref_times, grid_hz: float = 4.0) -> dict:
    """MAE / RMSE of the instantaneous-HR curves derived from beat times.

    Both beat series are turned into instantaneous HR (60/IBI placed at each
    later beat), interpolated onto a common time grid over their overlap, then
    compared. This is a beat-timing-sensitive HR/IBI error that does not require
    exact one-to-one beat matching.
    """
    est = np.asarray(est_times, float)
    ref = np.asarray(ref_times, float)
    if est.size < 3 or ref.size < 3:
        return dict(hr_mae=np.nan, hr_rmse=np.nan, ibi_mae_ms=np.nan, n=0)

    def inst_hr(t):
        ibi = np.diff(t)
        return t[1:], 60.0 / ibi, ibi * 1000.0

    te, he, ie = inst_hr(est)
    tr, hr, ir = inst_hr(ref)
    t0 = max(te[0], tr[0])
    t1 = min(te[-1], tr[-1])
    if t1 <= t0:
        return dict(hr_mae=np.nan, hr_rmse=np.nan, ibi_mae_ms=np.nan, n=0)
    grid = np.arange(t0, t1, 1.0 / grid_hz)
    he_i = np.interp(grid, te, he)
    hr_i = np.interp(grid, tr, hr)
    ie_i = np.interp(grid, te, ie)
    ir_i = np.interp(grid, tr, ir)
    return dict(hr_mae=mae(he_i, hr_i), hr_rmse=rmse(he_i, hr_i),
                ibi_mae_ms=mae(ie_i, ir_i), n=int(grid.size))
