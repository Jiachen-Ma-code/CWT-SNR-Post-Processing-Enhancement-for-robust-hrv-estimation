# Evaluation protocol

## Metric suite

Computed per subject ([`pyrppg/eval/`](../pyrppg/eval/)), then aggregated:

| dimension | metrics |
|---|---|
| heart rate | MAE / RMSE of HR; instantaneous-HR MAE (beat-timing sensitive) |
| inter-beat interval | IBI MAE (ms) over a common time grid |
| peak timing | mean abs timing error (ms) on matched beats; detection precision/recall/**F1** |
| HRV (time-domain) | **SDNN/SDRR**, **RMSSD**, **SDSD**, **pNN50**, pNN20 |
| signal quality | **SNR** (dB), composite **SQI** |

For each HRV metric we report, across subjects, both **correlation** (Pearson)
*and* **agreement**: **Lin's CCC** and a **Bland-Altman** bias + 95 % limits of
agreement ([`eval/metrics.py`](../pyrppg/eval/metrics.py)). A digital-health
audience weighs agreement above correlation - two methods can correlate at r~0.95
yet disagree by 30 ms of RMSSD.

**Aggregate per subject, not pooled.** Pooling beats across subjects lets a few
long recordings dominate; report per-subject metrics then mean/median +/- CI, and
test the proposed method vs each baseline with a paired test (Wilcoxon) with
multiple-comparison correction.

## Reference (ground truth)

`eval/reference.py` band-passes the contact PPG and detects beats with the **same
detector** used on the rPPG pulse, so estimate and reference are symmetric. The
oximeter's own HR trace is also recorded as a cross-check (`hr_oximeter`).

### Known reference-side issues

- **Video<->PPG time offset.** Both streams are currently assumed to start at t=0.
  A constant offset inflates *absolute* peak-timing error (it cancels in IBI/HRV
  but not in timing-MAE). Estimate it per subject by cross-correlating the rPPG
  and reference pulses, then shift before timing comparison.
- **GT peak detection.** The simple detector occasionally misses/doubles beats on
  some oximeter waveforms (visible as `hr_ref` != `hr_oximeter`). Use a
  PPG-specific systolic detector and reject physiologically impossible IBIs
  before computing reference HRV.

## The PRV-vs-HRV caveat

UBFC-rPPG ground truth is a **CMS50E fingertip pulse oximeter** - *contact PPG,
not ECG*. So:

1. What we estimate and what we compare against are both **pulse-rate
   variability (PRV)**, a proxy for ECG-derived HRV. Call it PRV (or
   "PPG-derived HRV") and cite the PRV<->HRV literature.
2. The oximeter has timing jitter and interpolation artefacts at the millisecond
   scale, so **RMSSD/pNN50 references are themselves noisy**. Treat them as
   approximate; report agreement (LoA) so reference noise is visible.

## UBFC-rPPG limitations for HRV

- recordings are ~**1 minute** -> ~60-120 beats -> **SDNN / long-term HRV are
  unreliable**; defensible targets are **short-term** metrics (RMSSD, pNN50,
  SDSD);
- subjects are mostly **still under good lighting** -> the proposed method's
  motion/illumination robustness is **under-stressed** on UBFC alone.

-> Mitigation: validate HRV on a second dataset that either *induces* variability
(**UBFC-Phys**: rest/speech/arithmetic tasks) or *stresses* robustness (**PURE**:
controlled head motion) or provides **ECG** ground truth (MAHNOB-HCI / MMSE-HR).

## Reproducibility

- fixed seeds in the synthetic generators; deterministic DSP;
- `requirements.txt` pins the stack; `tools/validate.py` is a numeric self-check;
- `experiments/run_baseline.py` writes a per-subject CSV **and** a summary CSV so
  every table is regenerable from one command;
- no PHI: only the public, de-identified UBFC dataset is used.
