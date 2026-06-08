"""rPPG extraction methods."""
from .chrom import chrom
from .green import green
from .pos import pos

METHODS = {"pos": pos, "chrom": chrom, "green": green}


def extract(method, R, G, B, fs, **kwargs):
    """Dispatch to an rPPG method by name (``pos`` | ``chrom`` | ``green``)."""
    if method not in METHODS:
        raise ValueError(f"unknown rPPG method {method!r}; choose from {list(METHODS)}")
    return METHODS[method](R, G, B, fs, **kwargs)


__all__ = ["pos", "chrom", "green", "extract", "METHODS"]
