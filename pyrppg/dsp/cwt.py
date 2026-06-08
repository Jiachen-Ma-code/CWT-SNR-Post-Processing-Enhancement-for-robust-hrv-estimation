"""Analytic Morlet continuous wavelet transform (Torrence & Compo, 1998) with
band-select denoising and inverse reconstruction.

Refactored from the browser-JS ``dsp/cwt.js`` so that reconstruction from an
arbitrary subset *or a soft per-scale weighting* of scales is a first-class
operation. That soft-weighted inverse (:func:`icwt_morlet` with ``weights``) is
the substrate for the SQI-weighted multi-band reconstruction in
:mod:`pyrppg.postproc.multiband`.
"""
from __future__ import annotations

import numpy as np

OMEGA0 = 6.0                  # Morlet central frequency
PI_M14 = np.pi ** -0.25
CDELTA = 0.776                # reconstruction constant for Morlet w0=6
PSI0_0 = PI_M14              # psi0(0) for Morlet


def _period_factor(w0: float = OMEGA0) -> float:
    return (4 * np.pi) / (w0 + np.sqrt(2 + w0 * w0))


def scale_to_freq(s, w0: float = OMEGA0):
    """Fourier-equivalent frequency (Hz) of a wavelet scale."""
    return 1.0 / (_period_factor(w0) * np.asarray(s, float))


def freq_to_scale(f, w0: float = OMEGA0):
    return 1.0 / (_period_factor(w0) * np.asarray(f, float))


def cwt_morlet(signal, dt, dj: float = 0.125, s0: float | None = None,
               J: int | None = None, omega0: float = OMEGA0):
    """Forward CWT.

    Returns ``(W, scales, freqs, n0)`` where ``W`` is the complex coefficient
    array of shape ``(n_scales, N)`` (``N`` is the zero-padded FFT length; use
    ``W[:, :n0]`` for valid samples), ``scales`` the wavelet scales, ``freqs``
    their Fourier-equivalent frequencies, and ``n0`` the original length.
    """
    signal = np.asarray(signal, float)
    n0 = signal.size
    n = 1 << (n0 - 1).bit_length()
    x = np.zeros(n)
    x[:n0] = signal - signal.mean()
    spectrum = np.fft.fft(x)
    k = np.arange(n)
    omega = np.where(k <= n / 2, k, k - n) * (2 * np.pi / (n * dt))
    if s0 is None:
        s0 = 2 * dt
    if J is None:
        J = max(1, int(np.floor(np.log2((n0 * dt) / s0) / dj)))
    scales = s0 * 2.0 ** (np.arange(J + 1) * dj)
    freqs = scale_to_freq(scales, omega0)
    coeffs = np.zeros((scales.size, n), complex)
    for j, s in enumerate(scales):
        norm = np.sqrt(2 * np.pi * s / dt) * PI_M14
        psi = np.where(omega > 0, norm * np.exp(-0.5 * (s * omega - omega0) ** 2), 0.0)
        coeffs[j] = np.fft.ifft(spectrum * psi)
    return coeffs, scales, freqs, n0


def icwt_morlet(coeffs, scales, dt, dj, n0, weights=None):
    """Inverse CWT (Torrence & Compo eq. 11), real reconstruction.

    Parameters
    ----------
    weights : array-like or None
        Optional per-scale weights (len == n_scales). ``None`` is equivalent to
        all-ones (standard inverse over the supplied scales). Values in ``[0, 1]``
        give a *soft* multi-band reconstruction - the basis of the proposed
        method. Hard band selection is just a 0/1 weight vector.
    """
    coeffs = np.asarray(coeffs)
    scales = np.asarray(scales, float)
    if weights is None:
        weights = np.ones(scales.size)
    weights = np.asarray(weights, float).reshape(-1, 1)
    factor = (dj * np.sqrt(dt)) / (CDELTA * PSI0_0)
    return factor * np.sum(weights * np.real(coeffs[:, :n0]) / np.sqrt(scales)[:, None], axis=0)


def scale_energy(coeffs, n0):
    """Per-scale L1 energy over valid samples (used for band selection)."""
    return np.abs(coeffs[:, :n0]).sum(axis=1)


def rescale_to(signal_ref, rec):
    """Rescale ``rec`` to match the variance of ``signal_ref``.

    Mirrors the MATLAB/JS ``wt_rec*(var(S)/var(wt_rec))**0.5``. Use with care:
    variance-matching distorts amplitude-based SQIs, so multi-band reconstruction
    keeps it optional.
    """
    rec = np.asarray(rec, float)
    vr = rec.var(ddof=1)
    if vr > 0:
        rec = rec * np.sqrt(np.asarray(signal_ref, float).var(ddof=1) / vr)
    return rec
