#!/usr/bin/env python3
"""Numerical self-checks of the pyrppg core on synthetic signals with a known
heart rate. Mirrors the checks from the original browser project's
``tools/validate.py`` but exercises the *Python package* directly.

Run:  python tools/validate.py
Exit code 0 = all checks pass.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyrppg.dsp.filters import fft_bandpass  # noqa: E402
from pyrppg.dsp.spectra import dominant_frequency  # noqa: E402
from pyrppg.hrv.coherence import coherence  # noqa: E402
from pyrppg.hrv.metrics import hrv_time  # noqa: E402
from pyrppg.hrv.peaks import find_peaks, peak_times  # noqa: E402
from pyrppg.io.synthetic import make_synthetic_rgb  # noqa: E402
from pyrppg.postproc.baseline import cwt_fixed_band, cwt_single_scale, cwt_snr_band  # noqa: E402
from pyrppg.postproc.multiband import cwt_multiband_sqi  # noqa: E402
from pyrppg.rppg import chrom, pos  # noqa: E402


def corr(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    s = make_synthetic_rgb(fs=30, dur=20, hr_hz=1.2, seed=0)
    R, G, B, fs, clean = s["R"], s["G"], s["B"], s["fs"], s["pulse"]
    expected = 72.0
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("1) FFT band-pass selectivity")
    fs2 = 100
    tt = np.arange(fs2 * 10) / fs2
    mix = (np.sin(2 * np.pi * 0.2 * tt) + np.sin(2 * np.pi * 1.2 * tt)
           + np.sin(2 * np.pi * 6 * tt))
    bp = fft_bandpass(mix, 0.7, 4.0, fs2)
    d = dominant_frequency(bp, fs2, 0.1, 10)
    check("passes 1.2 Hz, rejects 0.2/6 Hz", abs(d - 1.2) < 0.1, f"dominant={d:.3f} Hz")

    print("2) POS / CHROM recover heart rate")
    sp = pos(R, G, B, fs)
    sc = chrom(R, G, B, fs)
    bpm_pos = 60 * dominant_frequency(sp, fs, 0.7, 4.0)
    bpm_chrom = 60 * dominant_frequency(sc, fs, 0.7, 4.0)
    check("POS ~72 bpm", abs(bpm_pos - expected) < 5, f"{bpm_pos:.1f} bpm")
    check("POS corr clean pulse", abs(corr(sp, clean)) > 0.5, f"r={corr(sp, clean):.2f}")
    check("CHROM ~72 bpm", abs(bpm_chrom - expected) < 5, f"{bpm_chrom:.1f} bpm")

    print("3) CWT post-processing variants")
    for name, fn in [("cwt_fixed", cwt_fixed_band), ("cwt_single_scale", cwt_single_scale),
                     ("cwt_snr_band", cwt_snr_band), ("cwt_multiband_sqi", cwt_multiband_sqi)]:
        rec = fn(sp, fs)
        bpm = 60 * dominant_frequency(rec, fs, 0.7, 4.0)
        check(f"{name} ~72 bpm", abs(bpm - expected) < 6, f"{bpm:.1f} bpm")

    print("4) Peak detection + HRV metrics")
    rec = cwt_multiband_sqi(sp, fs)
    pk = find_peaks(rec, fs)
    pts = peak_times(rec, pk, fs)
    m = hrv_time(pts)
    check("beat count plausible (~24 in 20s @72bpm)", 18 <= m["n_beats"] <= 30,
          f"{m['n_beats']} beats")
    check("HRV BPM ~72", abs(m["hr"] - expected) < 6, f"{m['hr']:.1f} bpm")
    check("SDNN/RMSSD finite & positive", np.isfinite(m["sdnn"]) and m["sdnn"] > 0,
          f"SDNN={m['sdnn']:.1f} ms, RMSSD={m['rmssd']:.1f} ms")

    print("5) Coherence: coherent vs random RR")
    n_beats = 80
    rr_coh = 1000 * (0.83 + 0.05 * np.sin(2 * np.pi * 0.1 * np.arange(n_beats) * 0.83))
    rng = np.random.default_rng(1)
    rr_rnd = 1000 * (0.83 + 0.05 * rng.standard_normal(n_beats))
    c_coh, c_rnd = coherence(rr_coh), coherence(rr_rnd)
    check("coherent RR -> high coherence", c_coh > 0.4, f"coherent={c_coh:.2f}")
    check("coherent > random", c_coh > c_rnd, f"{c_coh:.2f} vs {c_rnd:.2f}")

    ok = all(results)
    print("\n" + ("ALL PASSED" if ok else f"{results.count(False)} CHECK(S) FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
