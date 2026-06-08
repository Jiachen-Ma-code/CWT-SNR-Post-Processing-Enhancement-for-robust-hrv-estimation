"""CHROM rPPG -- Chrominance method (de Haan & Jeanne, 2013).

Port of ``rppg/chrom.js``: build two chrominance signals and combine them as
``S = Xf - alpha * Yf``.
"""
from __future__ import annotations

import numpy as np

from ..dsp.filters import fft_bandpass, std


def chrom(R, G, B, fs, f1: float = 0.7, f2: float = 4.0):
    R = np.asarray(R, float)
    G = np.asarray(G, float)
    B = np.asarray(B, float)
    rn, gn, bn = R / R.mean(), G / G.mean(), B / B.mean()
    xs = 3 * rn - 2 * gn
    ys = 1.5 * rn + gn - 1.5 * bn
    xf, yf = fft_bandpass(xs, f1, f2, fs), fft_bandpass(ys, f1, f2, fs)
    alpha = std(xf) / (std(yf) or 1e-9)
    return xf - alpha * yf
