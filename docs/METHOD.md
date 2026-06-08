# Method design

## Pipeline

```
face video -> ROI mean-RGB -> rPPG (POS) -> post-processing -> peaks -> R-R -> HRV
                                              ^
                                  the post-processing stage
```

POS is kept fixed (it was the prior pipeline's extractor); the focus is the
**post-processing** stage. Everything is `numpy`/`scipy`; the CWT is an
analytic Morlet transform (Torrence & Compo, 1998), refactored so that
reconstruction from an arbitrary **soft per-scale weighting** is one call
([`dsp/cwt.py`](../pyrppg/dsp/cwt.py) -> `icwt_morlet(..., weights=)`). Every
post-processor is then just a choice of scale weights.

## SNR - one definition, used everywhere

To keep "CWT-SNR" precise and comparable, SNR is defined once
([`dsp/snr.py`](../pyrppg/dsp/snr.py)) in the de Haan / Wang convention:

> SNR(dB) = 10 * log10(P_signal / P_noise), where P_signal is spectral power in
> narrow bands around the pulse fundamental and its harmonics (+/-`bw` Hz), and
> P_noise is the remaining power in the cardiac band [f1, f2].

The pulse frequency is the in-band dominant frequency unless supplied.

## SQI taxonomy - the core insight

HRV **is** beat-to-beat timing irregularity. Therefore any quality index that
rewards *timing regularity*, if used to drive band selection, will suppress
genuine HRV. We split SQIs accordingly ([`sqi/sqi.py`](../pyrppg/sqi/sqi.py)):

| group | examples | use |
|---|---|---|
| **SAFE** (morphology / spectral, blind to timing) | skewness, kurtosis, **template-match** (beats *time-normalised* before comparison), **spectral SNR**, relative cardiac power | band selection / reconstruction weighting (yes) |
| **UNSAFE** (timing regularity) | IBI consistency, pulse-rate regularity, peak-stability-as-regularity | **diagnostics / reporting only** (no) never a selection objective |

The template-match SQI is SAFE *because* beats are resampled to a common length
before correlation - it scores morphology consistency while staying blind to how
the beat *timing* varies. This is the distinction that lets us denoise without
flattening HRV.

## Baselines (faithful prior behaviour)

[`postproc/baseline.py`](../pyrppg/postproc/baseline.py):

- **`bandpass`** - plain FFT/Butterworth band-pass; the "is the wavelet even
  needed?" ablation.
- **`cwt_fixed`** - keep all scales in a fixed [f1, f2]; what the browser repo
  actually shipped (a simplification of the original CWT-SNR).
- **`cwt_single_scale`** - keep only the most energetic in-band scale.
  Reproduces the original MATLAB behaviour; documented to collapse HRV. The
  **cautionary baseline**.
- **`cwt_snr_band`** - the faithful **prior CWT-SNR**: one band of scales around
  the SNR-optimal pulse frequency.

Method progression:
`cwt_single_scale` (HR ok / HRV destroyed) -> `cwt_snr_band` ->
`cwt_multiband_sqi` (HR ok **and** HRV preserved).

## Proposed: SQI-weighted multi-band reconstruction

[`postproc/multiband.py`](../pyrppg/postproc/multiband.py). Reconstruct from a
**band of scales** rather than one:

1. Estimate the pulse fundamental `f_p` (in-band dominant frequency).
2. **Band membership** (SAFE, preserves timing): a Gaussian weight in frequency
   around `f_p` with relative half-width `rel_bw` (default +/-25 %), plus a weaker
   band around the first harmonic `2 f_p`. Keeping a *band* of scales is what
   preserves beat-to-beat timing - a single tone cannot encode timing variation.
3. **Confidence gate** (SAFE, spectral): scale the whole reconstruction by a
   logistic of the window's spectral SNR - clean windows pass, noisy windows are
   attenuated. This never rewards timing regularity, so it cannot suppress HRV.
4. Soft-weighted inverse CWT -> reconstructed pulse.

`rel_bw` is the explicit **noise <-> HRV trade-off** knob: wider keeps more HRV but
admits more noise. The v0 weighting is hand-set; learning it (subject to an
HRV-preservation constraint) is left as future work -- see the TODO block in
`multiband.py`.

## Why this is HRV-preserving by construction

- selection criteria are **morphology/spectral**, never timing-regularity;
- reconstruction spans **multiple scales** (a band), so timing survives;
- evaluation includes an explicit check that estimated variability is not
  *shrunk* relative to the reference (the estimated-vs-reference RMSSD slope
  should stay ~ 1), so "looks clean" cannot be mistaken for "is faithful".
