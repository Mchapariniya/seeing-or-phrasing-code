#!/usr/bin/env python3
"""FaceDyn step 1: dynamic face track per event (our version of the 'dynamic video face tracking module' of arXiv 2501.07978).
The release has one person per video and face keypoints for every frame, so detection, multi-object tracking and
main-character selection are not needed: the target's face box at each sampled time comes from the keypoints.
For every core event, 16 time points are sampled uniformly over [annotated start - 2 s, annotated end] (not before the
input window). At each time point:
  face  the face box (1.6 x the keypoint extent, square) is cut from the high-resolution per-window face crop
        (data/face_crops, 512x512 from the native video) and resized to 224x224. If the face is outside that crop, the
        nearest valid time point is used instead (as in the paper) and the frame is flagged.
  body  the full camera frame from the target clip, resized to 203x360.
Output: data/facedyn/frames/<event>.npz (face uint8 [16,224,224,3], body uint8 [16,360,203,3], times, valid) and a status CSV.
  make_face_track.py --events dev150 --limit 6 --sheet"""
from __future__ import annotations
import argparse, csv, glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd
from si_root import ROOT


R = ROOT; L_HIST, MAX_S, N, CONF, LEAD = 5.0, 30.0, 16, 0.3, 2.0
FACE = list(range(0, 5)) + list(range(23, 91))

def grab(path: Path, times_s: np.ndarray, size: tuple[int, int] | None):
    """decode the frames nearest to the given times (seconds from the start of the file), reading forward once"""
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.clip(np.round(times_s * fps).astype(int), 0, max(n - 1, 0)); out, cur, fr = {}, -1, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx.min())); cur = int(idx.min()) - 1
    for i in sorted(set(idx.tolist())):
        while cur < i:
            ok, f = cap.read(); cur += 1
            if not ok: break
            fr = f
        if fr is not None: out[i] = fr if size is None else cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
    cap.release()
    return [out.get(int(i)) for i in idx]

def one(job: dict) -> dict:
    eid = job["eid"]; dst = R / "data/facedyn/frames" / f"{eid}.npz"
    if dst.exists() and dst.stat().st_size > 0: return {"event_id": eid, "status": "cached"}
    try:
        kp = np.load(job["kp"], mmap_mode="r"); fps_src = len(kp) / job["duration"]
        a = max(job["start"], job["t0"] - LEAD); times = np.linspace(a, job["t1"], N)
        body = grab(R / "data/omni_media/solo" / f"{eid}.mp4", times - job["start"], (203, 360))
        raw = grab(Path(job["crop"]), times - job["w0"], None); s = 512.0 / job["box_s"]; faces, valid = [], []
        for t, fr in zip(times, raw):
            p = np.asarray(kp[min(len(kp) - 1, int(round(t * fps_src)))])[FACE]; p = p[p[:, 2] > CONF]; ok = fr is not None and len(p) >= 10
            if ok:
                x = (p[:, 0] - job["box_x"]) * s; y = (p[:, 1] - job["box_y"]) * s
                cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2; side = 1.6 * max(x.max() - x.min(), y.max() - y.min(), 40.0)
                x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); side = int(round(side))
                ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x0 + side, 512), min(y0 + side, 512)
                ok = (ix1 - ix0) > 0 and (iy1 - iy0) > 0 and ((ix1 - ix0) * (iy1 - iy0)) >= 0.6 * side * side
                if ok:
                    pad = cv2.copyMakeBorder(fr, max(-y0, 0), max(y0 + side - 512, 0), max(-x0, 0), max(x0 + side - 512, 0), cv2.BORDER_REPLICATE)
                    c = pad[y0 + max(-y0, 0): y0 + max(-y0, 0) + side, x0 + max(-x0, 0): x0 + max(-x0, 0) + side]
                    faces.append(cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA))
            if not ok: faces.append(None)
            valid.append(bool(ok))
        if not any(valid) or any(b is None for b in body): return {"event_id": eid, "status": "no_face" if not any(valid) else "no_body"}
        vi = np.where(valid)[0]
        for i in range(N):
            if faces[i] is None: faces[i] = faces[int(vi[np.argmin(np.abs(vi - i))])]
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, face=np.stack(faces)[..., ::-1], body=np.stack(body)[..., ::-1], times=times.astype(np.float32), valid=np.array(valid))
        return {"event_id": eid, "status": "ok", "n_valid": int(sum(valid))}
    except Exception as e:  # noqa: BLE001
        return {"event_id": eid, "status": f"error:{type(e).__name__}:{str(e)[:60]}"}

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--events", default="dev150", choices=["dev150", "core"]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--sheet", action="store_true"); a = ap.parse_args()
    man = R / "pipeline/manifests"; ce = pd.read_parquet(man / "core_events.parquet").set_index("event_id"); part = pd.read_parquet(man / "partition.parquet").set_index("event_id")
    eids = sorted(part.index[part.dev150] if a.events == "dev150" else part.index[part.core])[: a.limit or None]
    tasks = {t["crop_id"]: t for t in csv.DictReader((man / "crop_tasks.csv").open())}; cmap = {(r.event_id, r.role): r.crop_id for r in pd.read_csv(man / "crop_map.csv").itertuples(False)}
    acq = {r["file_id"]: r for r in csv.DictReader((man / "acquisition_filelist.csv").open())}; dur = pd.read_csv(man / "durations.csv").set_index("file_id")
    cs = pd.concat([pd.read_csv(f) for f in glob.glob(str(man / "crop_status/*.csv")) + glob.glob(str(man / "crop_status_retry/*.csv"))]).drop_duplicates("crop_id", keep="last").set_index("crop_id")
    jobs = []
    for eid in eids:
        r = ce.loc[eid]; fid = r.target_file_id; cid = cmap[(eid, "target")]
        if fid not in dur.index or cid not in cs.index or not cs.loc[cid, "box_s"] > 0: continue
        w0 = float(tasks[cid]["w0"]); end = float(r.canon_end); start = max(float(r.canon_start) - L_HIST, end - MAX_S, w0)
        jobs.append({"eid": eid, "t0": float(r.canon_start), "t1": end, "start": start, "w0": w0, "duration": float(dur.loc[fid, "duration_s"]),
                     "box_x": float(cs.loc[cid, "box_x"]), "box_y": float(cs.loc[cid, "box_y"]), "box_s": float(cs.loc[cid, "box_s"]),
                     "crop": str(R / "data/face_crops" / fid / f"{cid}.mp4"), "kp": str(R / "data/raw" / acq[fid]["label"] / acq[fid]["split"] / "boxes_and_keypoints/keypoints" / f"{fid}.npy")})
    with ProcessPoolExecutor(a.workers) as ex: st = list(ex.map(one, jobs, chunksize=4))
    df = pd.DataFrame(st); (R / "data/facedyn").mkdir(parents=True, exist_ok=True)
    df.to_csv(R / "data/facedyn" / f"face_track_status_{a.events}{'_smoke' if a.limit else ''}.csv", index=False)
    print(len(eids), "events;", df.status.map(lambda x: x.split(":")[0]).value_counts().to_dict(), "| mean valid frames of 16:", round(df.n_valid.mean(), 2) if "n_valid" in df else "n/a")
    if a.sheet:
        rows = []
        for j in jobs[:6]:
            z = np.load(R / "data/facedyn/frames" / f"{j['eid']}.npz"); f = z["face"][::2][..., ::-1]; b = cv2.resize(z["body"][8][..., ::-1], (126, 224))
            rows.append(np.hstack([b] + [x for x in f]))
        out = R / "pipeline/results/smoke/face_track_sheet.png"; cv2.imwrite(str(out), np.vstack(rows)); print("sheet (body frame | 8 of the 16 tracked face frames per event):", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
