"""Proposed method: SQI-weighted, HRV-preserving multi-band CWT reconstruction.

Idea
----
Single-scale (``cwt_single_scale``) and single-band (``cwt_snr_band``) selection
collapse the pulse toward one frequency, which destroys the beat-to-beat timing
HRV depends on. Instead we reconstruct from a *band of scales* around the pulse
fundamental (and, optionally, its first harmonic), so multiple pulse-relevant
time-frequency components survive and beat timing is preserved -- while a SAFE
spectral confidence gate attenuates low-quality windows.

"SAFE" (see ``pyrppg/sqi/sqi.py``): the gating uses spectral SNR / morphology,
NOT timing regularity, so it cannot reward the removal of genuine HRV.

This v0 is deliberately simple; replacing the hand-set band shape and gate with
a learned, multi-SQI weighting is left as future work -- see the TODO list at the
bottom.
"""
from __future__ import annotations

import numpy as np

from ..dsp.cwt import cwt_morlet, icwt_morlet, rescale_to
from ..dsp.snr import pulse_snr, snr_to_weight
from ..dsp.spectra import dominant_frequency

_DJ = 0.125


def cwt_multiband_sqi(signal, fs, f1: float = 0.7, f2: float = 4.0, dj: float = _DJ,
                      rel_bw: float = 0.25, use_harmonic: bool = True,
                      snr_gate: bool = True, snr_ref: float = 0.0,
                      snr_scale: float = 4.0, rescale: bool = False,
                      return_weights: bool = False):
    """SQI-weighted multi-band CWT reconstruction (proposed method, v0).

    Parameters
    ----------
    f1, f2 : cardiac search band (Hz).
    rel_bw : relative half-width of the Gaussian scale-band around each
        pulse-relevant frequency (0.25 == +/-25%). Wider -> more HRV preserved,
        more noise admitted. This is the central HRV / noise trade-off knob.
    use_harmonic : also keep a (weaker) band around the first harmonic.
    snr_gate : attenuate the whole reconstruction by a SAFE spectral-SNR
        confidence in (0, 1).
    snr_ref, snr_scale : logistic midpoint / slope (dB) of the SNR gate.
    rescale : variance-match output to input (off by default).
    return_weights : also return ``{scales, freqs, weights, inband, f_pulse}``.
    """
    dt = 1.0 / fs
    coeffs, scales, freqs, n0 = cwt_morlet(signal, dt, dj=dj)
    inband = (freqs >= f1) & (freqs <= f2)
    f_pulse = dominant_frequency(signal, fs, f1, f2) or 1.2

    # SAFE band membership: a Gaussian band of scales around the fundamental
    # (keeps MULTIPLE scales -> preserves beat-to-beat timing / HRV).
    prox = np.exp(-0.5 * ((freqs - f_pulse) / (rel_bw * f_pulse)) ** 2)
    if use_harmonic and 2 * f_pulse <= f2:
        prox = prox + 0.5 * np.exp(-0.5 * ((freqs - 2 * f_pulse) / (rel_bw * 2 * f_pulse)) ** 2)
    weights = prox * inband

    # SAFE spectral confidence gate (global): clean window -> ~1, noisy -> <1.
    if snr_gate:
        g = snr_to_weight(pulse_snr(signal, fs, f_pulse=f_pulse, f1=f1, f2=f2),
                          snr_ref=snr_ref, scale=snr_scale)
        weights = weights * g

    if weights.sum() <= 0:                           # fallback: plain fixed band
        weights = inband.astype(float)

    rec = icwt_morlet(coeffs, scales, dt, dj, n0, weights=weights)
    if rescale:
        rec = rescale_to(signal, rec)
    if return_weights:
        return rec, dict(scales=scales, freqs=freqs, weights=weights,
                         inband=inband, f_pulse=f_pulse)
    return rec


# TODO -- future work / extensions, in priority order:
#  1. Per-band (not just global) SAFE SQI weighting: score the fundamental and
#     harmonic bands separately by spectral SNR + template-match morphology and
#     weight each band by its own confidence.
#  2. Integrate motion-artefact and illumination-variation SQIs as additional
#     SAFE gates. These need the raw ROI series (ROI mean luminance, inter-frame
#     displacement), not just the 1-D pulse -- thread them in via `context=`.
#  3. Learn `rel_bw`, harmonic weight, and the gate from a training split. Keep
#     it HRV-preserving: the objective must regress on held-out HR / IBI error,
#     NEVER on IBI regularity (which would reward destroying HRV).
#  4. Add an explicit HRV-preservation penalty: the slope of estimated-vs-
#     reference RMSSD should stay ~1 (no shrinkage of variability).
