"""Post-processing: prior baselines and the proposed multi-band method."""
from .baseline import (
    BASELINES,
    bandpass_fixed,
    cwt_fixed_band,
    cwt_single_scale,
    cwt_snr_band,
)
from .multiband import cwt_multiband_sqi

POSTPROC = dict(BASELINES)
POSTPROC["cwt_multiband_sqi"] = cwt_multiband_sqi


def postprocess(name, signal, fs, **kwargs):
    """Dispatch to a post-processor by name."""
    if name not in POSTPROC:
        raise ValueError(f"unknown post-processor {name!r}; choose from {list(POSTPROC)}")
    return POSTPROC[name](signal, fs, **kwargs)


__all__ = [
    "bandpass_fixed", "cwt_fixed_band", "cwt_single_scale", "cwt_snr_band",
    "cwt_multiband_sqi", "postprocess", "POSTPROC", "BASELINES",
]
