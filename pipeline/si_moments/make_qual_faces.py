#!/usr/bin/env python3
"""Display crops for the qualitative figure ONLY: a wider view of the head at the 16 time points of a moment, cut from the native video.
The tracked face frames that the model receives (make_face_track.py) are a square of 1.6 x the landmark extent centred on the face
landmarks, which have no point above the eyebrows, so they end near the hairline. For print, this script cuts a square of 2.4 x the extent
whose centre is moved up by 0.22 x the extent, so that the whole head is visible, and stores for every frame where the model's box lies
inside it. No model input and no result depends on these files.
The native video is downloaded from the public mirror, used and deleted (as in crop_faces.py).
 in : paper/ijcv/tables/fd_qual_ids.json (the moments of the figure, written by make_tables.py), data/facedyn/frames/<event>.npz (time points)
 out: data/facedyn/frames_qual/<event>.npz  (face uint8 [16, 288, 288, 3] RGB, model_box float [16, 4] = x0, y0, x1, y1 in crop pixels, valid)
  make_qual_faces.py [--keep-natives]"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from make_face_track import R, FACE, CONF, grab

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))   # code is found next to this file, data below the project root
from download_streams import S3_BASE, fetch  # noqa: E402

OUT_PX, SHOW, UP, MODEL = 288, 2.4, 0.22, 1.6

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--keep-natives", action="store_true"); a = ap.parse_args()
    man = R / "pipeline/manifests"; ids = json.load(open(R / "pipeline/paper/ijcv/tables/fd_qual_ids.json"))
    ce = pd.read_parquet(man / "core_events.parquet").set_index("event_id"); acq = {r["file_id"]: r for r in csv.DictReader((man / "acquisition_filelist.csv").open())}
    dur = pd.read_csv(man / "durations.csv").set_index("file_id"); out = R / "data/facedyn/frames_qual"; out.mkdir(parents=True, exist_ok=True); nat = R / "data/natives_tmp"; nat.mkdir(parents=True, exist_ok=True)
    for e in ids:
        fid = ce.loc[e, "target_file_id"]; lab, spl = acq[fid]["label"], acq[fid]["split"]; native = nat / f"{fid}.mp4"
        if not native.exists(): print(e, "download:", fetch(f"{S3_BASE}/{lab}/{spl}/video/{fid}.mp4", native), flush=True)
        times = np.load(R / "data/facedyn/frames" / f"{e}.npz")["times"].astype(float); kp = np.load(R / "data/raw" / lab / spl / "boxes_and_keypoints/keypoints" / f"{fid}.npy", mmap_mode="r")
        fps_src = len(kp) / float(dur.loc[fid, "duration_s"]); raw = grab(native, times, None); faces, boxes, valid = [], [], []
        for t, fr in zip(times, raw):
            p = np.asarray(kp[min(len(kp) - 1, int(round(t * fps_src)))])[FACE]; p = p[p[:, 2] > CONF]; ok = fr is not None and len(p) >= 10
            if ok:
                cx, cy = (p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2; ext = max(p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min())
                side = int(round(SHOW * ext)); x0, y0 = int(round(cx - side / 2)), int(round(cy - UP * ext - side / 2)); H, W = fr.shape[:2]
                pad = cv2.copyMakeBorder(fr, max(-y0, 0), max(y0 + side - H, 0), max(-x0, 0), max(x0 + side - W, 0), cv2.BORDER_REPLICATE)
                c = pad[y0 + max(-y0, 0): y0 + max(-y0, 0) + side, x0 + max(-x0, 0): x0 + max(-x0, 0) + side]; k = OUT_PX / side; m = MODEL * ext
                faces.append(cv2.resize(c, (OUT_PX, OUT_PX), interpolation=cv2.INTER_AREA)[..., ::-1]); boxes.append([(cx - m / 2 - x0) * k, (cy - m / 2 - y0) * k, (cx + m / 2 - x0) * k, (cy + m / 2 - y0) * k])
            else: faces.append(None); boxes.append([np.nan] * 4)
            valid.append(bool(ok))
        if not any(valid): print(e, "no frame with a located face"); continue
        vi = np.where(valid)[0]
        for i in range(len(faces)):
            if faces[i] is None: j = int(vi[np.argmin(np.abs(vi - i))]); faces[i], boxes[i] = faces[j], boxes[j]
        np.savez_compressed(out / f"{e}.npz", face=np.stack(faces), model_box=np.asarray(boxes, np.float32), valid=np.array(valid), times=times.astype(np.float32))
        print(e, "->", out / f"{e}.npz", "| located at", int(sum(valid)), "of", len(valid), "time points | native", raw[0].shape if raw[0] is not None else None, flush=True)
        if not a.keep_natives: native.unlink()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
