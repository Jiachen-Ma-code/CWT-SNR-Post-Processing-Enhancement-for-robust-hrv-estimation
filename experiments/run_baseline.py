#!/usr/bin/env python3
"""Run rPPG post-processing baselines + the proposed method over UBFC subjects
and report HR / IBI / peak-timing / HRV / SNR / SQI metrics against the contact-
PPG reference.

Example::

    python experiments/run_baseline.py \
        --data-root data/ubfc-rppg --roi face \
        --postprocs bandpass,cwt_fixed,cwt_single_scale,cwt_snr_band,cwt_multiband_sqi \
        --out results/baseline.csv

The mean-RGB trace is extracted once per subject and reused across all methods,
so adding post-processors is cheap. One subject failing does not abort the run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyrppg.eval import (  # noqa: E402
    bland_altman, ccc, instantaneous_hr_mae, mae, pearson, peak_timing_error,
)
from pyrppg.eval.reference import reference_hrv  # noqa: E402
from pyrppg.hrv.metrics import hrv_time  # noqa: E402
from pyrppg.hrv.peaks import find_peaks, peak_times  # noqa: E402
from pyrppg.io.roi import CenterROI, FaceROI  # noqa: E402
from pyrppg.io.ubfc import find_subjects, load_subject  # noqa: E402
from pyrppg.postproc import POSTPROC  # noqa: E402
from pyrppg.rppg import extract  # noqa: E402
from pyrppg.dsp.snr import pulse_snr  # noqa: E402
from pyrppg.sqi.sqi import signal_quality_index  # noqa: E402


def evaluate_subject(subj, methods, postprocs, f1=0.7, f2=4.0):
    rgb = subj["rgb"]
    fs = rgb["fps"]
    R, G, B = rgb["R"], rgb["G"], rgb["B"]
    ref = reference_hrv(subj["gt"], f1, f2)
    ref_pts = ref["peak_times"]
    rows = []
    for method in methods:
        raw = extract(method, R, G, B, fs)
        for pp in postprocs:
            try:
                pulse = POSTPROC[pp](raw, fs)
            except Exception as exc:  # pragma: no cover
                rows.append(dict(subject=subj["name"], method=method, postproc=pp,
                                 error=str(exc)))
                continue
            peaks = find_peaks(pulse, fs)
            pts = peak_times(pulse, peaks, fs, interpolate=True)
            est = hrv_time(pts)
            timing = peak_timing_error(pts, ref_pts)
            hr_err = instantaneous_hr_mae(pts, ref_pts)
            rows.append(dict(
                subject=subj["name"], method=method, postproc=pp,
                fs=round(fs, 3), n_beats_est=est["n_beats"], n_beats_ref=ref["n_beats"],
                # heart rate
                hr_est=est["hr"], hr_ref=ref["hr"], hr_oximeter=ref["hr_oximeter"],
                hr_abs_err=abs(est["hr"] - ref["hr"]) if np.isfinite(est["hr"]) else np.nan,
                inst_hr_mae=hr_err["hr_mae"], ibi_mae_ms=hr_err["ibi_mae_ms"],
                # peak timing
                timing_mae_ms=timing["timing_mae_ms"], beat_f1=timing["f1"],
                # HRV (per-subject values; correlations computed across subjects)
                sdnn_est=est["sdnn"], sdnn_ref=ref["sdnn"],
                rmssd_est=est["rmssd"], rmssd_ref=ref["rmssd"],
                pnn50_est=est["pnn50"], pnn50_ref=ref["pnn50"],
                # quality
                snr_db=pulse_snr(pulse, fs), sqi=signal_quality_index(pulse, fs)["sqi"],
            ))
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per (method, postproc): mean errors + across-subject HRV
    agreement (Pearson r and Lin's CCC of est vs ref)."""
    out = []
    for (method, pp), g in df.groupby(["method", "postproc"]):
        row = dict(method=method, postproc=pp, n=len(g))
        for col in ["hr_abs_err", "inst_hr_mae", "ibi_mae_ms", "timing_mae_ms",
                    "beat_f1", "snr_db", "sqi"]:
            row[f"{col}_mean"] = float(np.nanmean(g[col])) if col in g else np.nan
        for metric in ["sdnn", "rmssd", "pnn50"]:
            e, r = g[f"{metric}_est"].to_numpy(), g[f"{metric}_ref"].to_numpy()
            row[f"{metric}_r"] = pearson(e, r)
            row[f"{metric}_ccc"] = ccc(e, r)
            row[f"{metric}_mae"] = mae(e, r)
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/ubfc-rppg")
    ap.add_argument("--methods", default="pos")
    ap.add_argument("--postprocs",
                    default="bandpass,cwt_fixed,cwt_single_scale,cwt_snr_band,cwt_multiband_sqi")
    ap.add_argument("--roi", choices=["face", "center"], default="face")
    ap.add_argument("--downsample", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="limit frames per video (debug / speed)")
    ap.add_argument("--limit-subjects", type=int, default=None)
    ap.add_argument("--out", default="results/baseline.csv")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    postprocs = [p.strip() for p in args.postprocs.split(",") if p.strip()]
    for p in postprocs:
        if p not in POSTPROC:
            ap.error(f"unknown postproc {p!r}; choose from {list(POSTPROC)}")

    subjects = find_subjects(args.data_root)
    if args.limit_subjects:
        subjects = subjects[: args.limit_subjects]
    if not subjects:
        ap.error(f"no subjects found under {args.data_root!r}")
    print(f"found {len(subjects)} subject(s): {[os.path.basename(s) for s in subjects]}")
    print(f"methods={methods}  postprocs={postprocs}  roi={args.roi}")

    all_rows = []
    for sd in subjects:
        roi = FaceROI() if args.roi == "face" else CenterROI()
        vkw = dict(downsample=args.downsample)
        if args.max_seconds:
            vkw["max_frames"] = int(args.max_seconds * 30 / max(1, args.downsample))
        t0 = time.time()
        try:
            subj = load_subject(sd, roi=roi, **vkw)
        except Exception as exc:
            print(f"  [skip] {os.path.basename(sd)}: {exc}")
            continue
        rows = evaluate_subject(subj, methods, postprocs)
        all_rows.extend(rows)
        print(f"  {subj['name']}: {subj['rgb']['n']} frames @ {subj['rgb']['fps']:.2f} fps "
              f"-> {len(rows)} rows in {time.time() - t0:.1f}s")

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nper-subject rows -> {args.out}  ({len(df)} rows)")

    if "hr_abs_err" in df.columns:
        summ = summarize(df.dropna(subset=["hr_abs_err"]) if "hr_abs_err" in df else df)
        summ_path = args.out.replace(".csv", "_summary.csv")
        summ.to_csv(summ_path, index=False)
        pd.set_option("display.width", 200, "display.max_columns", 50)
        cols = ["method", "postproc", "n", "hr_abs_err_mean", "inst_hr_mae_mean",
                "ibi_mae_ms_mean", "timing_mae_ms_mean", "beat_f1_mean",
                "rmssd_mae", "rmssd_r", "snr_db_mean", "sqi_mean"]
        cols = [c for c in cols if c in summ.columns]
        print("\n=== summary (lower error is better; rmssd_r/ccc higher is better) ===")
        print(summ[cols].to_string(index=False))
        print(f"\nfull summary -> {summ_path}")


if __name__ == "__main__":
    main()
