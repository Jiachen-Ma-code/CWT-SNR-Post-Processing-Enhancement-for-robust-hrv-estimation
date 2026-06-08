"""Synthetic rPPG / contact-PPG generators with a known heart rate and injected
HRV. Used by the tests and the validation script so the whole pipeline can be
exercised with no dataset present."""
from __future__ import annotations

import numpy as np


def make_synthetic_rgb(fs: float = 30, dur: float = 20, hr_hz: float = 1.2,
                       mod_hz: float = 0.1, hrv: float = 0.06, noise: float = 0.4,
                       seed: int = 0) -> dict:
    """Per-frame mean-RGB traces of a pulsatile face under drift + noise.

    The instantaneous pulse frequency is modulated at ``mod_hz`` with depth
    ``hrv`` (this is the variability the post-processing must preserve). Green
    carries the strongest plethysmographic signal, as in real skin.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    inst_f = hr_hz + hrv * np.sin(2 * np.pi * mod_hz * t)
    phase = 2 * np.pi * np.cumsum(inst_f) / fs
    pulse = np.sin(phase) + 0.3 * np.sin(2 * phase)
    drift = 3 * np.sin(2 * np.pi * 0.05 * t)

    def chan(dc, gain):
        return dc + gain * pulse + drift + rng.normal(0, noise, n)

    return dict(t=t, R=chan(180, 1.5), G=chan(160, 3.0), B=chan(140, 0.6),
                pulse=pulse, fs=fs, hr_hz=hr_hz)


def make_synthetic_gt(fs: float = 30, dur: float = 20, hr_hz: float = 1.2,
                      mod_hz: float = 0.1, hrv: float = 0.06, noise: float = 0.05,
                      seed: int = 1) -> dict:
    """A synthetic ground-truth dict shaped like a parsed UBFC ``ground_truth``:
    ``{ppg, hr, time}``."""
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    inst_f = hr_hz + hrv * np.sin(2 * np.pi * mod_hz * t)
    phase = 2 * np.pi * np.cumsum(inst_f) / fs
    ppg = np.sin(phase) + 0.3 * np.sin(2 * phase) + rng.normal(0, noise, n) + 1.0
    return dict(ppg=ppg, hr=np.full(n, hr_hz * 60.0), time=t)
