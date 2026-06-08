# data/

Datasets live here and are **git-ignored** -- they are never committed. This
folder ships only with this note.

## No dataset needed to try the pipeline

It runs end-to-end on synthetic signals:

```bash
python tools/validate.py
python tests/test_smoke.py
```

## UBFC-rPPG (for real-video experiments)

Experiments use UBFC-rPPG (Bobbia et al., 2019). It is **access-controlled**:
distributed under a request form, not an open download, and **must not be
redistributed** (including via this repository). Obtain it from the official
source only:

  https://sites.google.com/view/ybenezeth/ubfcrppg

Then place it in the standard layout:

```
data/ubfc-rppg/UBFC/subject<N>/vid.avi
data/ubfc-rppg/UBFC/subject<N>/ground_truth.txt
```

or import a copy you obtained, and validate it:

```bash
python tools/download_ubfc.py --from /path/to/UBFC   # a directory or a .zip
python tools/download_ubfc.py --check                # validate the layout
```

Ground truth is a CMS50E fingertip pulse oximeter (a contact PPG, not ECG); see
[../docs/EVALUATION.md](../docs/EVALUATION.md) for what that means for the metrics.
