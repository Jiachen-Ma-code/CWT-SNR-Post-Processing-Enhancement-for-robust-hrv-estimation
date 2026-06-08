"""Signal-to-noise ratio estimators for rPPG pulse signals.

We adopt the de Haan & van Leest (2014) / Wang et al. (2017) convention: the SNR
of a pulse signal is the ratio of spectral energy in narrow bands around the
pulse fundamental and its harmonics to the energy in the remaining cardiac band.
Pinning down a single, citable SNR here keeps the baselines and the proposed
method directly comparable -- this is the "SNR" that drives CWT-SNR band
selection.
"""
from __future__ import annotations

import numpy as np

from .spectra import power_spectrum


def pulse_snr(signal, fs, f_pulse: float | None = None, f1: float = 0.7,
              f2: float = 4.0, bw: float = 0.2, n_harmonics: int = 2) -> float:
    """SNR in dB of a pulse signal around ``f_pulse`` (Hz).

    If ``f_pulse`` is ``None`` it is taken as the dominant in-band frequency.
    ``bw`` is the half-width (Hz) of the signal mask around the fundamental and
    each harmonic.
    """
    freqs, power = power_spectrum(signal, fs)
    band = (freqs >= f1) & (freqs <= f2)
    if not band.any() or power[band].sum() <= 0:
        return -np.inf
    if f_pulse is None:
        idx = np.where(band)[0]
        f_pulse = float(freqs[idx[np.argmax(power[idx])]])
    return band_snr(power, freqs, f_pulse, bw, n_harmonics, f1, f2)


def band_snr(power, freqs, f_pulse, bw: float = 0.2, n_harmonics: int = 2,
             f1: float = 0.7, f2: float = 4.0) -> float:
    """SNR (dB) given a precomputed power spectrum and a pulse frequency."""
    freqs = np.asarray(freqs, float)
    power = np.asarray(power, float)
    band = (freqs >= f1) & (freqs <= f2)
    sig = np.zeros_like(freqs, bool)
    for h in range(1, n_harmonics + 1):
        sig |= np.abs(freqs - h * f_pulse) <= bw
    sig &= band
    s = power[sig].sum()
    nse = power[band & ~sig].sum()
    if nse <= 0:
        return np.inf if s > 0 else -np.inf
    if s <= 0:
        return -np.inf
    return float(10.0 * np.log10(s / nse))


def snr_to_weight(snr_db, snr_ref: float = 0.0, scale: float = 3.0) -> float:
    """Map an SNR (dB) to a soft weight in (0, 1) via a logistic curve.

    Used by the multi-band reconstruction to turn per-band SNR/SQI into soft
    reconstruction weights. ``snr_ref`` is the 0.5-weight midpoint; ``scale``
    sets the transition sharpness (dB).
    """
    return float(1.0 / (1.0 + np.exp(-(np.asarray(snr_db, float) - snr_ref) / scale)))
