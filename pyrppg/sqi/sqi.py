"""Signal-quality indices (SQIs) for rPPG pulse signals.

DESIGN NOTE -- central to the HRV-preserving thesis of this project
-------------------------------------------------------------------
HRV *is* beat-to-beat timing irregularity. Any SQI that rewards *timing
regularity* (e.g. "inter-beat-interval consistency", "pulse-rate regularity"),
if used to drive band selection or reconstruction weighting, will
systematically suppress genuine HRV -- the exact failure mode of single-scale
CWT reconstruction. We therefore split SQIs into two groups:

  * SAFE for band selection -- measure *morphology* and *spectral purity*, not
    timing: skewness, kurtosis, template-match (beats time-normalised before
    comparison), spectral SNR, relative cardiac power.
  * UNSAFE for band selection -- measure *timing regularity*; useful only as
    diagnostics / reporting, never as a selection objective for an
    HRV-preserving method. These live in :func:`timing_regularity_cv` and are
    explicitly flagged.

The proposed multi-band method (``pyrppg.postproc.multiband``) weights bands
using SAFE SQIs only.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

from ..dsp.snr import pulse_snr
from ..dsp.spectra import band_power
from ..hrv.peaks import find_peaks


# --------------------------------------------------------------------------- #
# morphology / spectral SQIs  --  SAFE for band selection                     #
# --------------------------------------------------------------------------- #

def skewness_sqi(signal) -> float:
    """Skewness SQI (Krishnan et al., 2010). PPG pulses are positively skewed
    (sharp systolic upstroke); robust to baseline wander."""
    return float(skew(np.asarray(signal, float)))


def kurtosis_sqi(signal) -> float:
    """Excess kurtosis (Fisher) of the signal amplitude distribution."""
    return float(kurtosis(np.asarray(signal, float), fisher=True))


def relative_power_sqi(signal, fs, f1: float = 0.7, f2: float = 4.0,
                       f_lo: float = 1e-6, f_hi: float = 8.0) -> float:
    """Fraction of spectral power inside the cardiac band ``[f1, f2]`` relative
    to a wider ``[f_lo, f_hi]``. In ``[0, 1]``; higher == purer pulse."""
    total = band_power(signal, fs, f_lo, f_hi)
    if total <= 0:
        return 0.0
    return float(band_power(signal, fs, f1, f2) / total)


def spectral_snr_sqi(signal, fs, **kw) -> float:
    """Cardiac SNR (dB) -- a SAFE, spectral SQI (wraps ``dsp.snr.pulse_snr``)."""
    return pulse_snr(signal, fs, **kw)


def template_match_sqi(signal, fs, beat_len: int = 64,
                       min_bpm: float = 40, max_bpm: float = 200) -> float:
    """Mean correlation of each beat to the median beat *template*.

    Beats are time-normalised (resampled to ``beat_len``) BEFORE comparison, so
    this rewards consistent *morphology* while staying blind to beat *timing* --
    it does not penalise HRV (Orphanidou et al., 2015). Returns roughly
    ``[-1, 1]``; ``>= ~0.7`` indicates clean morphology.
    """
    x = np.asarray(signal, float)
    pk = find_peaks(x, fs, min_bpm=min_bpm, max_bpm=max_bpm)
    if pk.size < 3:
        return 0.0
    beats = []
    for a, b in zip(pk[:-1], pk[1:]):
        seg = x[a:b]
        if seg.size < 4:
            continue
        beats.append(np.interp(np.linspace(0, 1, beat_len),
                               np.linspace(0, 1, seg.size), seg))
    if len(beats) < 2:
        return 0.0
    beats = np.asarray(beats)
    template = np.median(beats, axis=0)
    t = template - template.mean()
    tn = np.linalg.norm(t) + 1e-12
    cors = []
    for be in beats:
        bc = be - be.mean()
        cors.append(float(bc @ t / ((np.linalg.norm(bc) + 1e-12) * tn)))
    return float(np.mean(cors))


def _logistic(z) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def signal_quality_index(signal, fs, weights=None) -> dict:
    """Aggregate the SAFE SQIs into one bounded score in ``[0, 1]`` plus parts.

    Each component is mapped through a bounded transform and averaged. Intended
    for per-window reporting and as a per-band quality estimate for
    reconstruction weighting.
    """
    skw = skewness_sqi(signal)
    tmpl = template_match_sqi(signal, fs)
    relp = relative_power_sqi(signal, fs)
    snr = spectral_snr_sqi(signal, fs)

    s_skew = _logistic(skw)                          # skew>0 -> >0.5
    s_tmpl = max(0.0, min(1.0, (tmpl + 1.0) / 2.0))  # corr [-1,1] -> [0,1]
    s_relp = max(0.0, min(1.0, relp))
    s_snr = _logistic(snr / 3.0) if np.isfinite(snr) else 0.0

    sub = np.array([s_skew, s_tmpl, s_relp, s_snr])
    w = np.ones(4) if weights is None else np.asarray(weights, float)
    sqi = float((sub * w).sum() / w.sum())
    return dict(sqi=sqi, skew=skw, template_match=tmpl,
                relative_power=relp, snr_db=snr)


# --------------------------------------------------------------------------- #
# timing-regularity diagnostics  --  UNSAFE for band selection                #
# --------------------------------------------------------------------------- #

def timing_regularity_cv(peak_times_sec) -> float:
    """Coefficient of variation of inter-beat intervals -- a *diagnostic* only.

    WARNING: do NOT use this to drive band selection in an HRV-preserving
    method. Minimising IBI variation is indistinguishable from destroying HRV.
    Provided for reporting and for gross-dropout artefact gating only.
    """
    pt = np.asarray(peak_times_sec, float)
    if pt.size < 3:
        return np.nan
    ibi = np.diff(pt)
    return float(ibi.std(ddof=1) / (ibi.mean() + 1e-12))
