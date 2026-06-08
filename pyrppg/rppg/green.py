"""Green-channel rPPG (Verkruysse et al., 2008): a detrended, sign-flipped green
trace. The simplest possible extractor -- a useful floor baseline."""
from __future__ import annotations

import numpy as np

from ..dsp.filters import detrend


def green(R, G, B, fs):
    g = np.asarray(G, float)
    return -detrend(g)  # invert so absorption dips become pulse peaks
