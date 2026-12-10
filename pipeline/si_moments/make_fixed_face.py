#!/usr/bin/env python3
"""Rung R2 input: face frames WITHOUT tracking (the analogue of the paper's "detected face regions fed to CLIP" row).
The fixed face box of the event window (data/face_crops, one keypoint-derived box per window, 512x512) is read at the SAME 16 time points
as the tracked frames (times stored in data/facedyn/frames/<event>.npz) and resized to 224x224; the face is not re-centred per frame.
Output: data/facedyn/frames_fixed/<event>.npz (face uint8 [16, 224, 224, 3] RGB).   make_fixed_face.py [--limit 16]"""
import argparse, csv, glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd
from make_face_track import R, grab

def one(job: dict) -> dict:
    dst = R / "data/facedyn/frames_fixed" / f"{job['eid']}.npz"
    if dst.exists() and dst.stat().st_size > 0: return {"event_id": job["eid"], "status": "cached"}
    try:
        times = np.load(R / "data/facedyn/frames" / f"{job['eid']}.npz")["times"].astype(float); fr = grab(Path(job["crop"]), times - job["w0"], (224, 224))
        ok = [f is not None for f in fr]
        if not any(ok): return {"event_id": job["eid"], "status": "no_frame"}
        vi = np.where(ok)[0]; fr = [f if f is not None else fr[int(vi[np.argmin(np.abs(vi - i))])] for i, f in enumerate(fr)]
        np.savez_compressed(dst, face=np.stack(fr)[..., ::-1]); return {"event_id": job["eid"], "status": "ok", "n_valid": int(sum(ok))}
    except Exception as e:  # noqa: BLE001
        return {"event_id": job["eid"], "status": f"error:{type(e).__name__}:{str(e)[:60]}"}

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    man = R / "pipeline/manifests"; d = pd.read_parquet(man / "facedyn_data.parquet"); eids = sorted(d[d.has_frames].event_id)[: a.limit or None]
    tasks = {t["crop_id"]: t for t in csv.DictReader((man / "crop_tasks.csv").open())}; cmap = {(r.event_id, r.role): r.crop_id for r in pd.read_csv(man / "crop_map.csv").itertuples(False)}
    ce = pd.read_parquet(man / "core_events.parquet").set_index("event_id")
    jobs = [{"eid": e, "w0": float(tasks[cmap[(e, "target")]]["w0"]), "crop": str(R / "data/face_crops" / ce.loc[e, "target_file_id"] / f"{cmap[(e, 'target')]}.mp4")} for e in eids]
    (R / "data/facedyn/frames_fixed").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex: st = pd.DataFrame(list(ex.map(one, jobs, chunksize=4)))
    st.to_csv(R / "data/facedyn" / f"fixed_face_status{'_smoke' if a.limit else ''}.csv", index=False)
    print(len(eids), "events;", st.status.map(lambda x: x.split(":")[0]).value_counts().to_dict(), "| mean valid frames of 16:", round(st.n_valid.mean(), 2) if "n_valid" in st else "n/a")
    if a.limit:
        rows = [np.hstack(list(np.load(R / "data/facedyn/frames_fixed" / f"{e}.npz")["face"][::2][..., ::-1]) + list(np.load(R / "data/facedyn/frames" / f"{e}.npz")["face"][::4][..., ::-1])) for e in eids[:5]]
        out = R / "pipeline/results/smoke/fixed_face_sheet.png"; cv2.imwrite(str(out), np.vstack(rows)); print("sheet (8 fixed-crop frames | 4 tracked frames per event):", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
