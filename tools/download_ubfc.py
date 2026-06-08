#!/usr/bin/env python3
"""Set up the UBFC-rPPG dataset for this project -- the compliant way.

UBFC-rPPG (Bobbia et al., 2019) is distributed under a REQUEST FORM; it is not an
open direct download. To use it you must request access and accept the dataset's
terms:

    https://sites.google.com/view/ybenezeth/ubfcrppg

This script does NOT bypass that access control and does NOT re-host the data. It
only helps you (1) import a copy you have already obtained and (2) validate the
local layout. The pipeline also runs end-to-end on synthetic data with no dataset
at all:

    python tools/validate.py
    python tests/test_smoke.py

Expected layout (UBFC-rPPG DATASET_2):

    data/ubfc-rppg/UBFC/subject<N>/vid.avi
    data/ubfc-rppg/UBFC/subject<N>/ground_truth.txt

Usage:
    python tools/download_ubfc.py --check               # validate data/ubfc-rppg
    python tools/download_ubfc.py --from /path/to/UBFC  # import a directory you obtained
    python tools/download_ubfc.py --from ubfc_rppg.zip  # import from a .zip
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import zipfile

OFFICIAL = "https://sites.google.com/view/ybenezeth/ubfcrppg"


def _subject_dirs(root):
    """subject* directories, allowing the extra nested UBFC/ folder."""
    cands = glob.glob(os.path.join(root, "subject*")) or \
        glob.glob(os.path.join(root, "*", "subject*"))
    return sorted(d for d in cands if os.path.isdir(d))


def check(out) -> int:
    subs = _subject_dirs(out)
    if not subs:
        print(f"[x] no subjects found under {out!r}.")
        print( "    Obtain UBFC-rPPG via the official request form, then import it:")
        print(f"      {OFFICIAL}")
        print( "      python tools/download_ubfc.py --from <dir-or-zip>")
        return 1
    complete = 0
    for d in subs:
        has_v = os.path.exists(os.path.join(d, "vid.avi"))
        has_g = os.path.exists(os.path.join(d, "ground_truth.txt"))
        if has_v and has_g:
            complete += 1
            print(f"  [ok]         {os.path.basename(d)}")
        else:
            miss = " ".join(m for m, ok in
                            (("vid.avi", has_v), ("ground_truth.txt", has_g)) if not ok)
            print(f"  [INCOMPLETE] {os.path.basename(d)}  (missing: {miss})")
    print(f"\n{complete}/{len(subs)} subject(s) complete under {out!r}")
    return 0 if complete else 1


def import_from(src, out) -> int:
    dst_root = os.path.join(out, "UBFC")
    os.makedirs(dst_root, exist_ok=True)

    if src.lower().endswith(".zip"):
        print(f"extracting {src} -> {out}")
        with zipfile.ZipFile(src) as z:
            z.extractall(out)
    elif os.path.isdir(src):
        subs = _subject_dirs(src)
        if not subs:
            print(f"[x] no subject* directories found under {src!r}", file=sys.stderr)
            return 1
        for d in subs:
            link = os.path.join(dst_root, os.path.basename(d))
            if os.path.exists(link):
                continue
            os.symlink(os.path.abspath(d), link)  # link, do not duplicate GBs of video
            print(f"  linked {os.path.basename(d)}")
    else:
        print(f"[x] --from must be a directory or a .zip file: {src!r}", file=sys.stderr)
        return 1
    return check(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/ubfc-rppg", help="destination root")
    ap.add_argument("--from", dest="src",
                    help="import an obtained copy (a directory of subjects, or a .zip)")
    ap.add_argument("--check", action="store_true",
                    help="validate the local layout (default action)")
    args = ap.parse_args()

    print(f"UBFC-rPPG official source (request form): {OFFICIAL}\n")
    if args.src:
        return import_from(args.src, args.out)
    return check(args.out)  # default action


if __name__ == "__main__":
    raise SystemExit(main())
