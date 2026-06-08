"""End-to-end offline rPPG -> HRV pipeline.

    RGB window
      -> rPPG method (pos | chrom | green)        -> raw pulse
      -> post-processing (baseline | multi-band)  -> clean pulse
      -> peak detection -> R-R intervals          -> HRV + coherence + SQI
"""
from __future__ import annotations

import numpy as np

from .dsp.snr import pulse_snr
from .dsp.spectra import dominant_frequency
from .hrv.coherence import coherence
from .hrv.metrics import hrv_time, rr_intervals
from .hrv.peaks import find_peaks, peak_times
from .postproc import postprocess
from .rppg import extract
from .sqi.sqi import signal_quality_index

DEFAULTS = dict(f1=0.7, f2=4.0, min_bpm=40, max_bpm=200)


def analyze_rgb(R, G, B, fs, method: str = "pos",
                postproc: str = "cwt_multiband_sqi", f1: float = 0.7, f2: float = 4.0,
                rppg_kwargs: dict | None = None, post_kwargs: dict | None = None,
                with_sqi: bool = True) -> dict:
    """Run the full pipeline on per-frame mean-RGB traces."""
    raw = extract(method, R, G, B, fs, **(rppg_kwargs or {}))
    pulse = postprocess(postproc, raw, fs, **(post_kwargs or {}))

    bpm_spectral = 60.0 * dominant_frequency(pulse, fs, f1, f2)
    peaks = find_peaks(pulse, fs, min_bpm=DEFAULTS["min_bpm"], max_bpm=DEFAULTS["max_bpm"])
    pts = peak_times(pulse, peaks, fs, interpolate=True)
    hrv = hrv_time(pts)
    rr = rr_intervals(pts)

    out = dict(method=method, postproc=postproc, fs=float(fs),
               pulse=pulse, raw=raw, peaks=peaks, peak_times=pts, rr=rr,
               bpm_spectral=float(bpm_spectral), snr_db=pulse_snr(pulse, fs),
               coherence=coherence(rr) if rr.size >= 3 else np.nan)
    out.update(hrv)
    if with_sqi:
        out["sqi"] = signal_quality_index(pulse, fs)
    return out


def analyze_video(path, fs: float | None = None, roi=None,
                  method: str = "pos", postproc: str = "cwt_multiband_sqi",
                  video_kwargs: dict | None = None, **kwargs) -> dict:
    """Convenience: extract the mean-RGB trace from a video, then analyze it."""
    from .io.ubfc import video_rgb_trace
    vid = video_rgb_trace(path, roi=roi, **(video_kwargs or {}))
    fs = fs or vid["fps"]
    out = analyze_rgb(vid["R"], vid["G"], vid["B"], fs,
                      method=method, postproc=postproc, **kwargs)
    out["rgb"] = vid
    return out
