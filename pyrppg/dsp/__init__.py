"""Digital signal processing core: filters, spectra, CWT, SNR."""
from .filters import (
    butter_bandpass,
    detrend,
    fft_bandpass,
    mean,
    moving_average,
    remove_mean,
    std,
    variance,
    zscore,
)
from .spectra import band_power, dominant_frequency, power_spectrum
from .cwt import (
    cwt_morlet,
    freq_to_scale,
    icwt_morlet,
    rescale_to,
    scale_energy,
    scale_to_freq,
)
from .snr import band_snr, pulse_snr, snr_to_weight

__all__ = [
    "mean", "std", "variance", "remove_mean", "detrend", "zscore",
    "fft_bandpass", "butter_bandpass", "moving_average",
    "power_spectrum", "dominant_frequency", "band_power",
    "cwt_morlet", "icwt_morlet", "scale_to_freq", "freq_to_scale",
    "scale_energy", "rescale_to",
    "pulse_snr", "band_snr", "snr_to_weight",
]
