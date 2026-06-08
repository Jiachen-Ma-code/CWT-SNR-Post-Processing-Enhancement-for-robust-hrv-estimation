"""Time-domain HRV / PRV metrics from beat (peak) times.

On UBFC the reference comes from a fingertip pulse oximeter, so strictly these
are *pulse-rate variability* (PRV) metrics; the field commonly reports them as
HRV. See ``docs/EVALUATION.md`` for the PRV-vs-HRV caveat.
"""
from __future__ import annotations

import numpy as np


def rr_intervals(peak_times_sec):
    """R-R (inter-beat) intervals in milliseconds from peak times in seconds."""
    pt = np.asarray(peak_times_sec, float)
    return 1000.0 * np.diff(pt) if pt.size >= 2 else np.array([])


def hrv_time(peak_times_sec) -> dict:
    """Time-domain HRV from peak times (s).

    Returns meanRR, SDNN (== MATLAB SDRR), RMSSD, SDSD, pNN50, pNN20, HR, and the
    beat count. NaNs when there are too few beats.
    """
    rr = rr_intervals(peak_times_sec)
    n = rr.size
    if n < 2:
        return dict(meanRR=np.nan, sdnn=np.nan, rmssd=np.nan, sdsd=np.nan,
                    pnn50=np.nan, pnn20=np.nan, hr=np.nan,
                    n_beats=int(n + 1) if n else 0)
    d = np.diff(rr)
    mean_rr = float(rr.mean())
    return dict(
        meanRR=mean_rr,
        sdnn=float(rr.std(ddof=1)),               # SDNN / SDRR
        rmssd=float(np.sqrt(np.mean(d ** 2))),    # RMSSD
        sdsd=float(d.std(ddof=1)),                # SDSD
        pnn50=float(100.0 * np.mean(np.abs(d) > 50)),
        pnn20=float(100.0 * np.mean(np.abs(d) > 20)),
        hr=float(60000.0 / mean_rr),
        n_beats=int(n + 1),
    )


def hrv_from_signal(pulse, fs, **peak_kwargs) -> dict:
    """Convenience: detect peaks on a pulse signal and return HRV + the beat times."""
    from .peaks import find_peaks, peak_times
    pk = find_peaks(pulse, fs, **peak_kwargs)
    pts = peak_times(pulse, pk, fs, interpolate=True)
    out = hrv_time(pts)
    out["peak_times"] = pts
    out["peaks"] = pk
    return out
