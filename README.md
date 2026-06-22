# CWT-SNR Post-Processing Enhancement for Robust HRV Estimation

**Signal-quality-aware, HRV-preserving multi-band CWT-SNR post-processing for
remote photoplethysmography (rPPG) -> heart-rate variability (HRV) from ordinary
face video.**

![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![dataset](https://img.shields.io/badge/dataset-UBFC--rPPG-orange)

> For research and education only. **Not a medical device.** Contains no PHI or
> patient-level data; experiments use only the public, de-identified UBFC-rPPG set.

The `pyrppg` package extracts a pulse signal from a face video with **POS**,
cleans it with a continuous-wavelet-transform (CWT) post-processing stage, and
reports a full suite of heart-rate and HRV metrics against a contact-PPG
reference. It is the offline, reproducible Python successor to a browser-only
real-time demo (`rppg-hrv-detection`), and it turns a flexible SNR band-pass
("CWT-SNR") into a robust, signal-quality-aware, **HRV-preserving** multi-band
reconstruction -- evaluated beyond correlation on a complete metric set.

---

## Contents

- [The problem](#the-problem)
- [The method](#the-method)
- [The key idea](#the-key-idea)
- [Highlights](#highlights)
- [Install](#install)
- [Quick start](#quick-start)
- [Python API](#python-api)
- [Data](#data)
- [Illustrative results](#illustrative-results)
- [Repository layout](#repository-layout)
- [Methods and baselines](#methods-and-baselines)
- [Evaluation](#evaluation)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

## The problem

Remote photoplethysmography (rPPG) recovers a pulse signal from facial video.
From that pulse we can estimate **heart rate (HR)** and, more importantly,
**heart-rate variability (HRV)** -- the beat-to-beat timing variation that
reflects autonomic nervous system activity.

The standard pipeline uses **POS** to extract a raw pulse, then a **CWT-SNR**
post-processing step to suppress lighting and motion noise. This pipeline has
four concrete problems:

1. **Single-scale CWT reconstruction destroys HRV.**
   The most common CWT clean-up keeps only the single most energetic wavelet
   scale. This collapses every beat to the same period -- the output looks clean
   (high SNR) but the beat-to-beat timing variation that HRV is computed from is
   gone. In our experiments, single-scale gives the highest SNR yet the worst
   RMSSD error.

2. **Single-band reconstruction loses pulse morphology.**
   A natural fix is to keep a band of scales around the pulse fundamental instead
   of one scale (`cwt_snr_band`). This recovers some timing variation, but a
   single band around the fundamental alone discards the **harmonic content**
   that shapes the pulse waveform -- sharp peaks, dicrotic notches, and the
   asymmetric beat shape that peak detectors rely on. Without harmonics, peak
   localisation is less precise and beat-to-beat timing still degrades.

3. **Signal-quality indices are HRV-hostile.**
   Intuitive quality measures -- IBI consistency, peak regularity, pulse
   stability -- all measure *regularity*. But HRV **is** irregularity. Gating
   reconstruction with these indices systematically erases real HRV, reinforcing
   the single-scale failure mode.

4. **Evaluation stops at correlation.**
   Existing work reports HRV quality as SDRR/RMSSD *correlation* only. A
   post-processed pulse can correlate well with the reference yet be wrong on
   absolute heart rate, inter-beat timing, or beat-to-beat variability.
   Correlation alone cannot reveal these failures.

This repository addresses all four: it provides a **multi-band, SQI-gated
CWT post-processing stage** that preserves HRV while suppressing noise, uses
only **SAFE (timing-blind) signal-quality indices**, and evaluates on a
**complete HR/HRV metric suite** (MAE, RMSE, Bland-Altman, Lin's concordance)
-- not just correlation.

## The method

```mermaid
flowchart LR
    subgraph Extract
        direction TB
        A["Face video / RGB"] --> B["ROI mean R, G, B"]
        B --> C["rPPG extraction: POS / CHROM"]
    end
    subgraph Postprocessing
        direction TB
        D["CWT time-frequency scalogram"] --> E["SQI-gated multi-band selection: CWT-SNR"]
        E --> F["Inverse CWT: HRV-preserving pulse"]
        F --> G["Peak detection: R-R intervals"]
        G --> H["HR and HRV: SDRR / RMSSD / pNN50"]
    end
    C --> D
```

POS is held fixed; the focus is the post-processing stage. The multi-band method
estimates the pulse fundamental, keeps a Gaussian **band of wavelet scales**
around it (and a weaker band at the first harmonic) so beat timing survives, and
attenuates the reconstruction by a SAFE spectral-SNR confidence gate. Full
derivation, the SNR definition, and the SQI taxonomy are in
[docs/METHOD.md](docs/METHOD.md).

## The key idea

After POS extracts a raw pulse, it still carries noise. A single-band or
single-scale CWT reconstruction cleans it but **collapses the pulse toward one
frequency, destroying the beat-to-beat timing that HRV is computed from** (the
old single-scale mode did exactly this). Instead we reconstruct from a **band of
wavelet scales** around the pulse fundamental and its harmonic, gated by
**signal-quality indices that score spectral purity and morphology -- not timing
regularity**. Keeping multiple pulse-relevant components preserves HRV while
suppressing out-of-band noise.

> **The central design choice.** Intuitive quality indices such as "IBI
> consistency", "pulse regularity", or "peak stability" measure *regularity*. But
> **HRV is irregularity.** Using them to select bands would systematically erase
> real HRV -- the very single-scale failure mode we are trying to fix. So this
> codebase splits SQIs into **SAFE** (morphology/spectral, blind to timing) and
> **UNSAFE** (timing-regularity, diagnostics only), and the method uses SAFE
> indices exclusively. See [`pyrppg/sqi/sqi.py`](pyrppg/sqi/sqi.py) and
> [docs/METHOD.md](docs/METHOD.md).

## Highlights

- **rPPG extractors:** POS (default), CHROM, green-channel.
- **Wavelet core:** analytic Morlet CWT / inverse CWT (Torrence & Compo) with
  arbitrary **soft per-scale reconstruction weights** -- every post-processor is
  just a choice of weights.
- **Five post-processors:** plain band-pass, fixed-band CWT, single-scale CWT
  (the cautionary HRV-killer), SNR-band CWT, and the multi-band SQI method.
- **SQI module** with an explicit, documented **SAFE vs UNSAFE** split.
- **Full evaluation:** HR error, IBI error, peak-timing error and detection F1,
  SDNN/SDRR, RMSSD, SDSD, pNN50 -- reported as MAE/RMSE **and** agreement
  (Bland-Altman bias + limits, Lin's concordance), per subject.
- **Batteries included:** UBFC loader, synthetic generators, end-to-end smoke
  tests, and a numeric self-check -- the whole pipeline runs with no dataset.
- **Reproducible:** pure `numpy`/`scipy` core, no training, deterministic seeds.

## Install

```bash
git clone https://github.com/Jiachen-Ma-code/CWT-SNR-Post-Processing-Enhancement-for-robust-hrv-estimation.git
cd CWT-SNR-Post-Processing-Enhancement-for-robust-hrv-estimation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # optional: import pyrppg from anywhere
```

The math core needs only `numpy`/`scipy`. Reading UBFC's uncompressed `.avi`
goes through `imageio` + `imageio-ffmpeg` (some pip OpenCV wheels ship without an
FFmpeg backend); OpenCV is still used for face detection.

## Quick start

```bash
python tools/validate.py                       # numeric self-checks (synthetic)
python tests/test_smoke.py                      # end-to-end pipeline, no data needed
# for real data, obtain UBFC-rPPG first (see Data), then:
python tools/download_ubfc.py --check           # validate data/ubfc-rppg
python experiments/run_baseline.py \
    --data-root data/ubfc-rppg --roi face \
    --out results/baseline.csv                  # baselines + multi-band vs reference
```

`run_baseline.py` writes a per-subject CSV and a summary CSV, and prints a
comparison table.

## Python API

Analyze per-frame mean-RGB traces (`R`, `G`, `B`) sampled at `fs` Hz:

```python
from pyrppg import analyze_rgb

out = analyze_rgb(R, G, B, fs=30, method="pos", postproc="cwt_multiband_sqi")
print(out["hr"], out["rmssd"], out["pnn50"], out["snr_db"])
print(out["sqi"]["sqi"])          # composite signal-quality index
```

Analyze a video file directly (face ROI + skin mask are applied for you):

```python
from pyrppg import analyze_video

out = analyze_video("data/ubfc-rppg/UBFC/subject1/vid.avi",
                    method="pos", postproc="cwt_multiband_sqi")
```

Swap the post-processing stage to compare methods:

```python
from pyrppg.postproc import POSTPROC          # dict of all post-processors
for name in POSTPROC:                          # bandpass, cwt_fixed,
    out = analyze_rgb(R, G, B, fs=30, postproc=name)   # cwt_single_scale,
    print(name, out["hr"], out["rmssd"])       # cwt_snr_band, cwt_multiband_sqi
```

Evaluate against the UBFC contact-PPG reference:

```python
from pyrppg.io.ubfc import load_subject
from pyrppg.io.roi import FaceROI
from pyrppg import analyze_rgb
from pyrppg.eval.reference import reference_hrv
from pyrppg.eval.metrics import peak_timing_error

subj = load_subject("data/ubfc-rppg/UBFC/subject1", roi=FaceROI())
rgb = subj["rgb"]
est = analyze_rgb(rgb["R"], rgb["G"], rgb["B"], rgb["fps"], postproc="cwt_multiband_sqi")
ref = reference_hrv(subj["gt"])
print("HR  est / ref:", est["hr"], ref["hr"])
print("timing error :", peak_timing_error(est["peak_times"], ref["peak_times"]))
```

## Data

**No dataset is needed to try the pipeline** -- it runs on synthetic signals
(`python tools/validate.py`, `python tests/test_smoke.py`). Start there.

For experiments on real video, use **UBFC-rPPG** (Bobbia et al., 2019). It is
**access-controlled**: distributed under a request form, not an open download,
and must not be redistributed.

1. Request access and accept the terms:
   <https://sites.google.com/view/ybenezeth/ubfcrppg>
2. Place the subjects under `data/ubfc-rppg/UBFC/subject<N>/` (each with
   `vid.avi` and `ground_truth.txt`), or import a copy you obtained, then validate:

   ```bash
   python tools/download_ubfc.py --from /path/to/UBFC   # a directory or a .zip
   python tools/download_ubfc.py --check                # validate the layout
   ```

Ground truth is a **CMS50E fingertip pulse oximeter** (a *contact PPG*, not ECG),
so the variability estimated here is strictly **pulse-rate variability (PRV)**, a
proxy for ECG-derived HRV; see [docs/EVALUATION.md](docs/EVALUATION.md) for what
that means for the metrics. Datasets are git-ignored and never committed.

> **Note -- unofficial mirror.** A community mirror of a few UBFC subjects exists
> on Hugging Face (`thachha901/UBFC`). It is **not** the official distribution;
> if you use it for quick testing, that is your own responsibility and is subject
> to UBFC's license, not part of this project. Prefer the official form above.

## Illustrative results

3-subject public mirror, POS rPPG, face ROI (`run_baseline.py`).
**These numbers are illustrative only** (n = 3). Lower is better, except the last
three columns.

| post-processing | HR err (bpm) | IBI err (ms) | **RMSSD err (ms)** | RMSSD r | SNR (dB) | SQI |
|---|---|---|---|---|---|---|
| bandpass (no wavelet)          | 9.7 | 91.6 | 74.1 | 0.93 | 7.2 | 0.86 |
| cwt_fixed (shipped JS)         | 5.4 | 73.9 | 44.6 | 0.92 | 7.6 | 0.86 |
| cwt_single_scale (HRV killer)  | 5.2 | 63.0 | 40.9 | 0.90 | **11.1** | 0.86 |
| cwt_snr_band (SNR single band) | 5.4 | 58.9 | 35.5 | 0.96 | 11.3 | 0.87 |
| **cwt_multiband_sqi**          | **5.2** | 63.6 | **34.9** | **0.98** | 9.9 | **0.87** |

Read the story, not the digits: **single-scale gives the highest SNR but the
worst HRV** (clean-looking, variability collapsed), whereas the **multi-band
method has the lowest RMSSD error and highest RMSSD agreement** while matching HR
accuracy -- i.e. it denoises without flattening HRV. Re-run on the full
42-subject set for representative numbers.

## Repository layout

```
pyrppg/
  rppg/        POS, CHROM, green-channel extractors
  dsp/         filters, spectra, Morlet CWT/iCWT (soft per-scale weights), SNR
  sqi/         signal-quality indices (SAFE vs UNSAFE split -- see the design note)
  postproc/    baseline.py (bandpass, cwt_fixed, cwt_single_scale, cwt_snr_band)
               multiband.py (SQI-weighted multi-band reconstruction)
  hrv/         peak detection (sub-sample), time-domain HRV, coherence
  io/          UBFC loader, face/skin ROI, synthetic generators
  eval/        ground-truth references + agreement/error metrics (Bland-Altman, CCC)
  pipeline.py  RGB/video -> rPPG -> post-proc -> peaks -> HRV
experiments/   run_baseline.py + configs
tools/         validate.py, download_ubfc.py
tests/         synthetic end-to-end smoke tests
docs/          METHOD.md, EVALUATION.md  (method and evaluation notes)
```

## Methods and baselines

The study axis is the post-processing stage; everything else is held fixed.

| name | what it does | role |
|---|---|---|
| `bandpass` | plain FFT/Butterworth band-pass, no wavelet | "is the wavelet needed?" ablation |
| `cwt_fixed` | keep all scales in a fixed `[f1, f2]` | what the browser repo shipped |
| `cwt_single_scale` | keep only the most energetic in-band scale | cautionary HRV-killer |
| `cwt_snr_band` | one band of scales around the SNR-optimal frequency | SNR single-band |
| `cwt_multiband_sqi` | SQI-weighted band of scales (fundamental + harmonic) | multi-band |

Method progression: `cwt_single_scale` (HR ok / HRV destroyed) -> `cwt_snr_band`
-> `cwt_multiband_sqi` (HR ok **and** HRV preserved).

## Evaluation

Per subject, then aggregated with both correlation and **agreement**:

- **Heart rate:** MAE/RMSE; instantaneous-HR MAE (beat-timing sensitive).
- **Inter-beat interval:** IBI MAE over a common time grid.
- **Peak timing:** mean abs timing error; detection precision/recall/F1.
- **HRV (time-domain):** SDNN/SDRR, RMSSD, SDSD, pNN50, pNN20.
- **Quality:** SNR (dB), composite SQI.
- **Agreement:** Bland-Altman bias + 95% limits, Lin's concordance (CCC).

See [docs/EVALUATION.md](docs/EVALUATION.md) for definitions, the PRV-vs-HRV
caveat, UBFC limitations, and the statistical notes.

## Reproducing the experiments

```bash
source .venv/bin/activate
python tools/download_ubfc.py --check                       # validate your UBFC copy
python experiments/run_baseline.py --data-root data/ubfc-rppg \
    --roi face --out results/baseline.csv
# -> results/baseline.csv (per subject) and results/baseline_summary.csv
```

Useful flags: `--methods pos,chrom`, `--postprocs <comma-list>`,
`--roi face|center`, `--downsample N`, `--limit-subjects N`,
`--max-seconds S`. Outputs are deterministic.

## Limitations

Read before trusting any number:

- **n = 3** in the public mirror; run the full 42-subject set for any claim.
- **Video<->PPG time offset** is not yet estimated (both assumed to start at 0),
  which inflates *absolute* peak-timing error uniformly across methods.
- **Reference-side peak detection** on the oximeter PPG is imperfect on some
  subjects (the device's own HR trace is recorded as a cross-check).
- UBFC is PPG-referenced, mostly still, ~1 min -> favours short-term PRV
  (RMSSD/pNN50); long-term HRV (SDNN) is unreliable.

## References

- Wang, den Brinker, Stuijk, de Haan. *Algorithmic principles of remote PPG.* IEEE TBME, 2017.
- de Haan & Jeanne. *Robust pulse rate from chrominance-based rPPG.* IEEE TBME, 2013.
- Torrence & Compo. *A practical guide to wavelet analysis.* BAMS, 1998.
- Bobbia, Macwan, Benezeth, Mansouri, Dubois. *Unsupervised skin tissue segmentation for remote photoplethysmography.* Pattern Recognition Letters, 2019. (UBFC-rPPG)
- Orphanidou et al. *Signal-quality indices for the electrocardiogram and photoplethysmogram.* IEEE JBHI, 2015.

## License

MIT -- see [LICENSE](LICENSE). Copyright (c) 2026 Jiachen Ma.
