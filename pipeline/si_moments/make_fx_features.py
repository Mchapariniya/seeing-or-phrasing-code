#!/usr/bin/env python3
"""Precompute the auxiliary face-encoder features (frozen FaceXFormer encoder, fx_core.py) for the tracked face frames of every event.
 in : data/facedyn/frames/<event>.npz (face [16, 224, 224, 3] uint8)
 out: data/facedyn/fx_feat.npy  float16 [events, 16 frames, 16 tokens (4x4), 256]   and   data/facedyn/fx_index.parquet (event_id, row)
  make_fx_features.py [--limit 32]"""
import argparse, time
import numpy as np, pandas as pd, torch
from fx_core import FaceEncoder
from analysis_common import R

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    d = pd.read_parquet(R / "manifests/facedyn_data.parquet"); d = d[d.has_frames].sort_values("event_id").reset_index(drop=True)
    if a.limit: d = d.head(a.limit)
    enc = FaceEncoder().cuda(); out = R.parent / "data/facedyn"; sfx = "_smoke" if a.limit else ""
    feat = np.lib.format.open_memmap(out / f"fx_feat{sfx}.npy", mode="w+", dtype=np.float16, shape=(len(d), 16, 16, 256)); t0 = time.time()
    for i, r in enumerate(d.itertuples()):
        face = torch.from_numpy(np.load(r.frames)["face"]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): f = enc(face)
        feat[i] = f.float().cpu().numpy().astype(np.float16)
        if i % 500 == 0: print(f"  {i}/{len(d)} {time.time() - t0:.0f}s", flush=True)
    feat.flush(); d[["event_id"]].assign(row=np.arange(len(d))).to_parquet(out / f"fx_index{sfx}.parquet", index=False)
    x = np.asarray(feat[:min(64, len(d))], dtype=np.float32)
    print(f"DONE {len(d)} events in {time.time() - t0:.0f}s; feature mean {x.mean():.3f} std {x.std():.3f}; finite {np.isfinite(x).all()}; "
          f"std across frames within an event {x.std(axis=1).mean():.3f}, across events {x.mean(axis=1).std(axis=0).mean():.3f}", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
