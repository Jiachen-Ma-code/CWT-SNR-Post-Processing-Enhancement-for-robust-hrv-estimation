"""HeartMath-style cardiac coherence from the R-R tachogram (port of
``hrv/coherence.js``): peak-band / total-band power of the resampled RR series in
0.04-0.4 Hz."""
from __future__ import annotations

import numpy as np


def coherence(rr_ms, band_low: float = 0.04, band_high: float = 0.4,
              peak_half: float = 0.03, fs_resample: float = 4.0) -> float:
    rr = np.asarray(rr_ms, float) / 1000.0
    if rr.size < 4:
        return np.nan
    rr_time = np.cumsum(rr)
    tq = np.arange(0, rr_time[-1], 1.0 / fs_resample)
    if tq.size < 4:
        return np.nan
    sig = np.interp(tq, rr_time, rr)
    n = sig.size
    nfft = 1 << (n - 1).bit_length()
    w = np.hamming(n)
    x = np.zeros(nfft)
    x[:n] = (sig - sig.mean()) * w
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_resample)
    band = (freqs > band_low) & (freqs < band_high)
    if not band.any():
        return np.nan
    fb, pb = freqs[band], power[band]
    pf = fb[np.argmax(pb)]
    peak_band = pb[(fb > pf - peak_half) & (fb < pf + peak_half)].sum()
    total = pb.sum()
    return float(peak_band / total) if total > 0 else np.nan
