"""POS rPPG -- Plane Orthogonal to Skin (Wang et al., 2017).

Canonical sliding-window overlap-add implementation (port of ``rppg/pos.js``).
Takes per-frame mean R, G, B traces and returns a raw pulse signal.
"""
from __future__ import annotations

import numpy as np


def pos(R, G, B, fs, window_sec: float = 1.6):
    R = np.asarray(R, float)
    G = np.asarray(G, float)
    B = np.asarray(B, float)
    n = R.size
    L = max(2, int(round(window_sec * fs)))
    H = np.zeros(n)
    if n < L:
        return H

    for t in range(0, n - L + 1):
        mr = R[t:t + L].mean() or 1e-9
        mg = G[t:t + L].mean() or 1e-9
        mb = B[t:t + L].mean() or 1e-9
        rn = R[t:t + L] / mr
        gn = G[t:t + L] / mg
        bn = B[t:t + L] / mb
        # S = [[0, 1, -1], [-2, 1, 1]] * normalized RGB
        s1 = gn - bn
        s2 = -2 * rn + gn + bn
        sd2 = s2.std(ddof=1)
        alpha = (s1.std(ddof=1) / sd2) if sd2 > 0 else 0.0
        h = s1 + alpha * s2
        H[t:t + L] += h - h.mean()  # overlap-add
    return H
