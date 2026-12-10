#!/usr/bin/env python3
"""Stage 2c': crop tasks that still need a face crop after the moment table was rebuilt with the measured durations.

The moment table is built twice (docs/PIPELINE.md): the exact video durations are only known after the first face-crop pass has probed
the native videos, and with them some windows are clipped differently. `make_crop_tasks.py` then writes a new task list, in which the
crop id encodes file and window. This script lists the tasks of the new list that have no successful crop yet, so that
`crop_faces.py --tasks crop_tasks_retry.csv --status-dir crop_status_retry` cuts exactly those.
  in : <manifests>/crop_tasks.csv, <manifests>/crop_status/*.csv (first pass)
  out: <manifests>/crop_tasks_retry.csv (same columns as crop_tasks.csv, all in batch 0)
This script was written for the repository. The list of our run was made interactively and held 106 tasks; this script gives the same 106
plus 2 tasks of two files whose native video could not be probed in either pass (their events are excluded from the core set).
  make_crop_retry.py [--manifests pipeline/manifests]"""
from __future__ import annotations
import argparse, glob
from pathlib import Path
import pandas as pd
from si_root import ROOT


R = ROOT

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--manifests", type=Path, default=R / "pipeline/manifests"); ap.add_argument("--out", type=Path, default=None); a = ap.parse_args()
    t = pd.read_csv(a.manifests / "crop_tasks.csv"); cs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(a.manifests / "crop_status/*.csv")))])
    done = set(cs[cs.status == "ok"].crop_id); r = t[~t.crop_id.isin(done)].copy(); r["batch"] = 0
    out = a.out or a.manifests / "crop_tasks_retry.csv"; r.to_csv(out, index=False)
    print(f"{len(t)} tasks, {len(t) - len(r)} with a crop from the first pass, {len(r)} to cut -> {out}"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
