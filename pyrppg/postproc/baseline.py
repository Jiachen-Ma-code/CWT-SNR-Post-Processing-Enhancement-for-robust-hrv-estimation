"""Post-processing baselines for the CWT-SNR study.

These reproduce *prior* behaviour so the proposed multi-band method has faithful
comparison points:

  * ``bandpass_fixed``    -- plain band-pass (FFT or Butterworth); no wavelet.
  * ``cwt_fixed_band``    -- keep ALL CWT scales in a FIXED ``[f1, f2]`` band and
                             inverse-transform. This is what the browser-JS repo
                             actually shipped (a simplification of the original
                             CWT-SNR).
  * ``cwt_single_scale``  -- keep ONLY the single most energetic in-band scale.
                             Reproduces the original MATLAB behaviour; known to
                             collapse HRV -- the *cautionary* baseline.
  * ``cwt_snr_band``      -- the prior "CWT-SNR": keep ONE narrow band of scales
                             around the SNR-optimal pulse frequency.

The intended progression is:
    cwt_single_scale (HR ok / HRV destroyed)
      -> cwt_snr_band (prior)
        -> cwt_multiband_sqi (proposed: HR ok AND HRV preserved).
"""
from __future__ import annotations

import numpy as np

from ..dsp.cwt import cwt_morlet, icwt_morlet, rescale_to, scale_energy
from ..dsp.filters import butter_bandpass, detrend, fft_bandpass
from ..dsp.spectra import dominant_frequency

_DJ = 0.125


def bandpass_fixed(signal, fs, f1: float = 0.7, f2: float = 4.0, kind: str = "fft"):
    """Plain band-pass with no wavelet machinery (the 'is CWT even needed?'
    ablation lives here)."""
    sig = detrend(signal)
    if kind == "butter":
        return butter_bandpass(sig, f1, f2, fs)
    return fft_bandpass(sig, f1, f2, fs)


def _band_mask(freqs, f1, f2):
    return (freqs >= f1) & (freqs <= f2)


def cwt_fixed_band(signal, fs, f1: float = 0.75, f2: float = 4.0, rescale: bool = True):
    """Keep all scales in ``[f1, f2]`` (the shipped browser-JS behaviour)."""
    dt = 1.0 / fs
    coeffs, scales, freqs, n0 = cwt_morlet(signal, dt, dj=_DJ)
    w = _band_mask(freqs, f1, f2).astype(float)
    rec = icwt_morlet(coeffs, scales, dt, _DJ, n0, weights=w)
    return rescale_to(signal, rec) if rescale else rec


def cwt_single_scale(signal, fs, f1: float = 0.75, f2: float = 4.0, rescale: bool = True):
    """Keep ONLY the single most energetic in-band scale.

    Cautionary baseline: collapses the pulse toward one frequency and suppresses
    HRV (documented in the original project as 'artificially suppresses HRV')."""
    dt = 1.0 / fs
    coeffs, scales, freqs, n0 = cwt_morlet(signal, dt, dj=_DJ)
    inband = _band_mask(freqs, f1, f2)
    energy = np.where(inband, scale_energy(coeffs, n0), -np.inf)
    w = np.zeros(scales.size)
    w[int(np.argmax(energy))] = 1.0
    rec = icwt_morlet(coeffs, scales, dt, _DJ, n0, weights=w)
    return rescale_to(signal, rec) if rescale else rec


def cwt_snr_band(signal, fs, f1: float = 0.7, f2: float = 4.0,
                 half_bw: float = 0.4, rescale: bool = True):
    """Prior CWT-SNR: keep ONE band of scales around the SNR-optimal pulse
    frequency (the in-band dominant frequency), i.e. scales whose Fourier
    frequency lies within +/- ``half_bw`` of it."""
    dt = 1.0 / fs
    coeffs, scales, freqs, n0 = cwt_morlet(signal, dt, dj=_DJ)
    f_pulse = dominant_frequency(signal, fs, f1, f2) or 1.2
    w = ((freqs >= f_pulse - half_bw) & (freqs <= f_pulse + half_bw)).astype(float)
    if w.sum() == 0:
        w = _band_mask(freqs, f1, f2).astype(float)
    rec = icwt_morlet(coeffs, scales, dt, _DJ, n0, weights=w)
    return rescale_to(signal, rec) if rescale else rec


BASELINES = {
    "bandpass": bandpass_fixed,
    "cwt_fixed": cwt_fixed_band,
    "cwt_single_scale": cwt_single_scale,
    "cwt_snr_band": cwt_snr_band,
}
