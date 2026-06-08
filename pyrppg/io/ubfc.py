"""UBFC-rPPG dataset loader.

Layout (DATASET_2, the realistic set)::

    <root>/subject<N>/vid.avi             uncompressed RGB, 640x480, ~30 fps
    <root>/subject<N>/ground_truth.txt    3 rows: [PPG waveform, HR (bpm), time (s)]

Ground truth is a CMS50E fingertip pulse oximeter -- a *contact PPG*, not ECG;
derived variability metrics are therefore PRV references (see docs/EVALUATION.md).

Videos are uncompressed (~1.5 GB/min), so frames are streamed and reduced to a
per-frame mean-RGB trace -- never all held in memory at once.
"""
from __future__ import annotations

import glob
import os

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .roi import CenterROI, FaceROI


def read_ground_truth(path) -> dict:
    """Parse a UBFC ``ground_truth.txt`` into ``{ppg, hr, time}``."""
    arr = np.loadtxt(path)
    if arr.ndim == 1:  # rare single-row variants
        return dict(ppg=arr, hr=np.array([]), time=np.array([]))
    ppg = arr[0]
    hr = arr[1] if arr.shape[0] > 1 else np.array([])
    time = arr[2] if arr.shape[0] > 2 else np.array([])
    return dict(ppg=np.asarray(ppg, float), hr=np.asarray(hr, float),
                time=np.asarray(time, float))


def gt_fs(gt) -> float:
    """Effective PPG sampling rate from the timestamp row (Hz)."""
    t = np.asarray(gt.get("time", []), float)
    if t.size >= 2:
        dt = np.median(np.diff(t))
        if dt > 0:
            return float(1.0 / dt)
    return 30.0


def video_rgb_trace(path, roi=None, max_frames: int | None = None,
                    downsample: int = 1) -> dict:
    """Stream ``vid.avi`` and return per-frame mean-RGB traces + fps.

    Frames are read with imageio's ffmpeg backend (the bundled ffmpeg reads
    UBFC's uncompressed ``rawvideo`` AVIs, which the pip OpenCV wheel's AVF
    backend cannot). imageio yields RGB frames; we hand a contiguous BGR view to
    the ROI so the cv2-based detector/colour code stays in its native order.

    Parameters
    ----------
    roi : object with ``mean_rgb(frame_bgr) -> (R, G, B)``. Defaults to FaceROI.
    max_frames : stop early after this many *kept* frames (debugging).
    downsample : keep every ``downsample``-th frame (effective fps divides).
    """
    import imageio  # local import: only needed for video IO

    if roi is None:
        roi = FaceROI()
    reader = imageio.get_reader(path, "ffmpeg")
    meta = reader.get_meta_data()
    fps = meta.get("fps", 30.0) or 30.0

    R, G, B = [], [], []
    idx = kept = 0
    try:
        for frame in reader:
            if downsample > 1 and (idx % downsample) != 0:
                idx += 1
                continue
            bgr = np.ascontiguousarray(frame[:, :, 2::-1])  # RGB -> BGR
            r, g, b = roi.mean_rgb(bgr)
            R.append(r); G.append(g); B.append(b)
            idx += 1; kept += 1
            if max_frames and kept >= max_frames:
                break
    finally:
        reader.close()
    return dict(R=np.asarray(R), G=np.asarray(G), B=np.asarray(B),
                fps=float(fps / downsample), n=kept)


def load_subject(subject_dir, roi=None, **video_kwargs) -> dict:
    """Load one subject: ``{name, rgb, gt}``."""
    gt = read_ground_truth(os.path.join(subject_dir, "ground_truth.txt"))
    rgb = video_rgb_trace(os.path.join(subject_dir, "vid.avi"), roi=roi, **video_kwargs)
    return dict(name=os.path.basename(subject_dir.rstrip("/")), rgb=rgb, gt=gt)


def find_subjects(root) -> list:
    """Return sorted subject directories under a UBFC root (handles the extra
    nested ``UBFC/`` folder some mirrors add)."""
    cands = glob.glob(os.path.join(root, "subject*")) or \
        glob.glob(os.path.join(root, "*", "subject*"))
    return sorted(d for d in cands if os.path.isdir(d))
