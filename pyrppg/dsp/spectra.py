"""Spectral helpers: windowed power spectrum, dominant-frequency picking, band power."""
from __future__ import annotations

import numpy as np


def power_spectrum(signal, fs, nfft: int | None = None, window: str = "hann"):
    """Return ``(freqs, power)`` of a zero-meaned, windowed, zero-padded signal."""
    signal = np.asarray(signal, float)
    n0 = signal.size
    if nfft is None:
        nfft = 1 << (n0 - 1).bit_length()
    if window == "hann":
        w = np.hanning(n0)
    elif window == "hamming":
        w = np.hamming(n0)
    else:
        w = np.ones(n0)
    x = np.zeros(nfft)
    x[:n0] = (signal - signal.mean()) * w
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, power


def dominant_frequency(signal, fs, f1, f2) -> float:
    """Dominant frequency (Hz) within ``[f1, f2]``. Mirrors ``dsp/fft.js``."""
    freqs, power = power_spectrum(signal, fs)
    band = (freqs >= f1) & (freqs <= f2)
    if not band.any():
        return 0.0
    idx = np.where(band)[0]
    return float(freqs[idx[np.argmax(power[idx])]])


def band_power(signal, fs, f1, f2) -> float:
    freqs, power = power_spectrum(signal, fs)
    band = (freqs >= f1) & (freqs <= f2)
    return float(power[band].sum())
