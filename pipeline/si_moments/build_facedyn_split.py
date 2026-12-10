#!/usr/bin/env python3
"""The one fixed split of the method experiments (fixed on 18 Nov 2026), written once and read by every later script.
  test   fold 0 of the component-disjoint folds (all events of its components)
  val    whole components of folds 1-4 covering about 20% of their events (seed 42; same procedure as train_vl2.py --hold-frac 0.2 --hold-by events)
  train  the rest
No person, and no person connected to one through a shared recording, is in two parts. Refuses to overwrite.
Output: manifests/facedyn_split.parquet (event_id, split, fold, component_id, condition, vad_state, paired_1p_3p) and facedyn_split_report.json"""
import json
import numpy as np, pandas as pd
from analysis_common import R

def main() -> int:
    dest = R / "manifests/facedyn_split.parquet"
    if dest.exists(): raise SystemExit(f"refusing to overwrite {dest}")
    d = pd.read_parquet(R / "manifests/facedyn_data.parquet"); d = d[d.has_frames].copy(); rng = np.random.default_rng(42)
    tr = d[d.fold != 0]; comps = np.array(sorted(tr.component_id.unique())); rng.choice(comps, size=max(1, int(round(len(comps) * 0.2))), replace=False)   # same generator state as train_vl2.py
    size = tr.groupby("component_id").size(); target = 0.2 * len(tr); hold, tot = set(), 0
    for c in rng.permutation(comps):
        if tot >= target: break
        if tot + size[c] <= 1.3 * target: hold.add(c); tot += int(size[c])
    d["split"] = np.where(d.fold == 0, "test", np.where(d.component_id.isin(hold), "val", "train"))
    cs = {s: set(d[d.split == s].component_id) for s in ("train", "val", "test")}
    assert not (cs["train"] & cs["val"]) and not (cs["train"] & cs["test"]) and not (cs["val"] & cs["test"])
    d[["event_id", "split", "fold", "component_id", "condition", "vad_state", "paired_1p_3p"]].to_parquet(dest, index=False)
    rep = {s: {"events": int((d.split == s).sum()), "components": len(cs[s]), "improvised": int(((d.split == s) & (d.condition == "improvised")).sum()),
               "naturalistic": int(((d.split == s) & (d.condition == "naturalistic")).sum()), "paired": int(d[d.split == s].paired_1p_3p.sum())} for s in ("train", "val", "test")}
    (R / "manifests/facedyn_split_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
