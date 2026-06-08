"""pyrppg -- traditional rPPG -> HRV with CWT-SNR multi-band post-processing.

Offline research re-implementation of a browser-based rPPG pipeline, with a
signal-quality-aware, HRV-preserving multi-band CWT post-processing stage,
evaluated on UBFC-rPPG with a full HR/HRV metric suite.
"""
from .pipeline import analyze_rgb, analyze_video

__version__ = "0.1.0"
__all__ = ["analyze_rgb", "analyze_video"]
