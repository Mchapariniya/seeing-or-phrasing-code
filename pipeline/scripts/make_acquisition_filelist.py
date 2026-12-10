#!/usr/bin/env python3
"""Acquisition list: every video of every interaction that has at least one file with third-person annotations.

Input: `filelist.csv` of the official Seamless Interaction toolbox (assets folder of github.com/facebookresearch/seamless_interaction).
Output: pipeline/manifests/acquisition_filelist.csv (the columns of the file list plus `interaction_key`), ordered by interaction, with
the files of an interaction in the order of the official file list.

THE ROW ORDER MATTERS: `build_folds.py` labels the dyad components and breaks ties between folds in the order in which it meets the
files, so another order gives other folds, and with them another partition and another split. This script was written for the
repository; the list used in the paper was made interactively. It reproduces that list exactly, rows and order.

  python make_acquisition_filelist.py --filelist code/seamless_interaction/assets/filelist.csv
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("SI_ROOT") or Path(__file__).resolve().parents[2])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "pipeline/manifests/acquisition_filelist.csv")
    a = ap.parse_args()
    f = pd.read_csv(a.filelist)
    f["interaction_key"] = f.file_id.str.rsplit("_", n=1).str[0]  # V<vendor>_S<session>_I<interaction>, without the participant
    keep = set(f[f.has_annotation_3p == 1].interaction_key)
    out = f[f.interaction_key.isin(keep)].sort_values("interaction_key", kind="stable").reset_index(drop=True)   # stable: file-list order inside an interaction
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} files of {out.interaction_key.nunique()} interactions -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
