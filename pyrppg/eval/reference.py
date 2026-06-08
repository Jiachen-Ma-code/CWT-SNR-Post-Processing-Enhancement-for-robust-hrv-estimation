"""Reference HR / IBI / HRV from the ground-truth contact PPG.

UBFC ground truth is a fingertip pulse oximeter (CMS50E): the file gives a PPG
waveform, an HR trace, and per-sample timestamps. We band-pass the PPG and detect
systolic peaks with the SAME detector used on the rPPG pulse, so reference and
estimate are computed symmetrically. The resulting variability metrics are PRV
references (pulse-rate variability); see ``docs/EVALUATION.md`` for the caveat.
"""
from __future__ import annotations

import numpy as np

from ..dsp.filters import detrend, fft_bandpass
from ..hrv.metrics import hrv_time
from ..hrv.peaks import find_peaks, peak_times
from ..io.ubfc import gt_fs


def reference_pulse(gt, f1: float = 0.7, f2: float = 4.0):
    """Band-passed reference PPG and its sampling rate."""
    ppg = np.asarray(gt["ppg"], float)
    fs = gt_fs(gt)
    return fft_bandpass(detrend(ppg), f1, f2, fs), fs


def reference_beats(gt, f1: float = 0.7, f2: float = 4.0):
    """Reference systolic beat times (s) and the PPG sampling rate."""
    pulse, fs = reference_pulse(gt, f1, f2)
    pk = find_peaks(pulse, fs)
    pts = peak_times(pulse, pk, fs, interpolate=True)
    return pts, fs


def reference_hrv(gt, f1: float = 0.7, f2: float = 4.0) -> dict:
    """Reference HRV from the contact PPG, plus the oximeter's own HR trace."""
    pts, fs = reference_beats(gt, f1, f2)
    out = hrv_time(pts)
    out["peak_times"] = pts
    out["fs"] = fs
    hr = np.asarray(gt.get("hr", []), float)
    out["hr_oximeter"] = float(np.nanmean(hr)) if hr.size else np.nan
    return out
