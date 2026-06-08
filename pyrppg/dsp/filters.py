"""Basic time-series helpers and band-pass filters.

The FFT rectangular band-pass mirrors the ``bpfilt`` used in the original MATLAB
rPPG pipeline (and the browser-JS port ``dsp/filters.js``): FFT -> zero bins
outside ``[f1, f2]`` -> inverse FFT -> real part. A zero-phase Butterworth
band-pass is also provided for a smoother passband / comparison.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.signal import detrend as _sp_detrend


def mean(a) -> float:
    return float(np.mean(a))


def std(a, ddof: int = 1) -> float:
    """Sample standard deviation (ddof=1), matching MATLAB/numpy std(ddof=1)."""
    a = np.asarray(a, float)
    return float(a.std(ddof=ddof)) if a.size > ddof else 0.0


def variance(a, ddof: int = 1) -> float:
    s = std(a, ddof)
    return s * s


def remove_mean(a):
    a = np.asarray(a, float)
    return a - a.mean()


def detrend(a, type: str = "linear"):
    """Remove a least-squares linear trend (mirrors filters.js ``detrend``)."""
    a = np.asarray(a, float)
    if a.size < 2:
        return a.copy()
    return _sp_detrend(a, type=type)


def fft_bandpass(signal, f1, f2, fs):
    """Rectangular FFT band-pass: zero all bins with ``|f|`` outside ``[f1, f2]``.

    Faithful mirror of ``dsp/filters.js`` ``bandpass`` and ``tools/validate.py``.
    """
    signal = np.asarray(signal, float)
    n0 = signal.size
    n = 1 << (n0 - 1).bit_length()
    x = np.zeros(n)
    x[:n0] = signal - signal.mean()
    spectrum = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    mask = (np.abs(freqs) >= f1) & (np.abs(freqs) <= f2)
    spectrum[~mask] = 0.0
    return np.real(np.fft.ifft(spectrum))[:n0]


def butter_bandpass(signal, f1, f2, fs, order: int = 4):
    """Zero-phase Butterworth band-pass (filtfilt). Falls back to the FFT
    band-pass for signals too short for ``filtfilt`` padding."""
    signal = np.asarray(signal, float)
    nyq = 0.5 * fs
    lo, hi = max(f1 / nyq, 1e-6), min(f2 / nyq, 0.999999)
    b, a = butter(order, [lo, hi], btype="band")
    pad = 3 * max(len(a), len(b))
    if signal.size <= pad:
        return fft_bandpass(signal, f1, f2, fs)
    return filtfilt(b, a, signal - signal.mean())


def moving_average(x, win: int):
    x = np.asarray(x, float)
    win = int(win)
    if win <= 1:
        return x.copy()
    k = np.ones(win) / float(win)
    return np.convolve(x, k, mode="same")


def zscore(x):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return (x - x.mean()) / (s if s > 0 else 1.0)
