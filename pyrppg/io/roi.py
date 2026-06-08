"""Face ROI + skin segmentation for per-frame mean RGB.

A Haar-cascade face detector (re-run every ``detect_every`` frames and cached)
selects a forehead/cheek region; a YCrCb skin mask restricts the average to skin
pixels. Falls back to a centred box when no face is found (UBFC subjects are
centred and mostly still, so this is rarely needed).

This is the place to swap in a stronger landmark model (e.g. MediaPipe) later;
the rest of the pipeline only needs ``mean_rgb(frame_bgr) -> (R, G, B)``.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - cv2 optional for non-video use
    cv2 = None

_CASCADE = None


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _CASCADE


class FaceROI:
    """Stateful per-frame ROI mean-RGB extractor.

    By default the face box is *locked* after the first confident detection.
    UBFC subjects are largely stationary, so a fixed box is far more stable than
    re-detecting every few frames (which steps the ROI and injects broadband
    noise into the mean-RGB trace -- the failure that wrecked a high-motion
    subject in early runs). Set ``lock=False`` to re-detect every
    ``detect_every`` frames instead.
    """

    def __init__(self, lock: bool = True, detect_every: int = 15, skin: bool = True):
        if cv2 is None:
            raise ImportError("opencv (cv2) is required for video ROI extraction")
        self.lock = lock
        self.detect_every = detect_every
        self.skin = skin
        self.bbox = None
        self._locked = False
        self._i = 0

    def _detect(self, gray):
        faces = _cascade().detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        return tuple(max(faces, key=lambda f: f[2] * f[3]))  # largest face

    def mean_rgb(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        need = self.bbox is None or (not self._locked and self._i % self.detect_every == 0)
        if need:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            found = self._detect(gray)
            if found is not None:
                self.bbox = found
                if self.lock:
                    self._locked = True
        self._i += 1

        if self.bbox is None:                       # centred fallback box
            cx, cy, bw, bh = w // 2, h // 2, w // 4, h // 4
            x0, y0, x1, y1 = cx - bw, cy - bh, cx + bw, cy + bh
        else:                                        # forehead+cheeks sub-region
            x, y, bw, bh = self.bbox
            x0, x1 = x + int(0.2 * bw), x + int(0.8 * bw)
            y0, y1 = y + int(0.10 * bh), y + int(0.70 * bh)

        roi = frame_bgr[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if roi.size == 0:
            roi = frame_bgr

        if self.skin:
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
            mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
            if int(mask.sum()) > 50:
                sel = roi[mask]
                return float(sel[:, 2].mean()), float(sel[:, 1].mean()), float(sel[:, 0].mean())

        return (float(roi[:, :, 2].mean()),
                float(roi[:, :, 1].mean()),
                float(roi[:, :, 0].mean()))


class CenterROI:
    """Dependency-light fixed central box (no detector). Useful for quick runs."""

    def __init__(self, frac: float = 0.25):
        self.frac = frac

    def mean_rgb(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        cx, cy = w // 2, h // 2
        bw, bh = int(w * self.frac), int(h * self.frac)
        roi = frame_bgr[cy - bh:cy + bh, cx - bw:cx + bw]
        return (float(roi[:, :, 2].mean()),
                float(roi[:, :, 1].mean()),
                float(roi[:, :, 0].mean()))
