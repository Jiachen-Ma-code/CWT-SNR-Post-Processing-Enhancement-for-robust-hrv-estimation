"""Signal-quality indices. See ``sqi.py`` for the SAFE-vs-UNSAFE design note."""
from .sqi import (
    kurtosis_sqi,
    relative_power_sqi,
    signal_quality_index,
    skewness_sqi,
    spectral_snr_sqi,
    template_match_sqi,
    timing_regularity_cv,
)

# SQIs that are SAFE to use as a band-selection / reconstruction objective
# (morphology + spectral; blind to beat timing, so they do not suppress HRV).
SAFE_SQIS = (
    "skewness_sqi",
    "kurtosis_sqi",
    "relative_power_sqi",
    "spectral_snr_sqi",
    "template_match_sqi",
)

__all__ = [
    "skewness_sqi", "kurtosis_sqi", "relative_power_sqi", "spectral_snr_sqi",
    "template_match_sqi", "signal_quality_index", "timing_regularity_cv",
    "SAFE_SQIS",
]
