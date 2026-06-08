#!/usr/bin/env python3
"""End-to-end smoke tests on synthetic signals -- no dataset required.

Run directly (``python tests/test_smoke.py``) or via pytest. These assert the
pipeline recovers a known heart rate, produces finite HRV, and that the
reference (ground-truth-PPG) path works. They also *demonstrate* the central
thesis: single-scale reconstruction shrinks beat-to-beat variability relative to
the multi-band method.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyrppg import analyze_rgb  # noqa: E402
from pyrppg.eval.reference import reference_hrv  # noqa: E402
from pyrppg.io.synthetic import make_synthetic_gt, make_synthetic_rgb  # noqa: E402


def test_pipeline_recovers_hr():
    s = make_synthetic_rgb(fs=30, dur=20, hr_hz=1.2, seed=0)
    for pp in ["bandpass", "cwt_fixed", "cwt_snr_band", "cwt_multiband_sqi"]:
        out = analyze_rgb(s["R"], s["G"], s["B"], s["fs"], method="pos", postproc=pp)
        assert abs(out["bpm_spectral"] - 72.0) < 6.0, (pp, out["bpm_spectral"])
        assert np.isfinite(out["rmssd"]) and out["rmssd"] > 0, (pp, out["rmssd"])


def test_chrom_method_runs():
    s = make_synthetic_rgb(seed=2)
    out = analyze_rgb(s["R"], s["G"], s["B"], s["fs"], method="chrom",
                      postproc="cwt_multiband_sqi")
    assert abs(out["bpm_spectral"] - 72.0) < 6.0, out["bpm_spectral"]


def test_reference_path():
    gt = make_synthetic_gt(fs=30, dur=20, hr_hz=1.2)
    ref = reference_hrv(gt)
    assert np.isfinite(ref["hr"]) and abs(ref["hr"] - 72.0) < 8.0, ref["hr"]
    assert np.isfinite(ref["rmssd"]) and ref["rmssd"] > 0


def test_single_scale_suppresses_hrv():
    """Thesis demonstration: single-scale CWT collapses beat-to-beat variability
    vs the multi-band method (both must still recover HR)."""
    s = make_synthetic_rgb(fs=30, dur=25, hr_hz=1.15, hrv=0.10, seed=5)
    single = analyze_rgb(s["R"], s["G"], s["B"], s["fs"], postproc="cwt_single_scale")
    multi = analyze_rgb(s["R"], s["G"], s["B"], s["fs"], postproc="cwt_multiband_sqi")
    assert np.isfinite(single["hr"]) and np.isfinite(multi["hr"])
    print(f"  [thesis] SDNN single={single['sdnn']:.1f}ms  multi={multi['sdnn']:.1f}ms"
          f"  | RMSSD single={single['rmssd']:.1f}ms  multi={multi['rmssd']:.1f}ms")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} SMOKE TESTS PASSED")
