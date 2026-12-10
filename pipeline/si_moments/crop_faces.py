#!/usr/bin/env python3
"""Stage 2b: batched native-video face cropping (download -> crop -> delete).

For one batch of files from crop_tasks.csv:
  1. download the native video (1080x1920 or 2160x3840, depending on the site) from Meta S3 (if not present)
  2. download box/keypoints npy on demand (if the stream job hasn't yet)
  3. for every (window) task of the file, compute a fixed square face box
     from the released COCO-WholeBody keypoints (head 0-4 + face 23-90),
     falling back to the person box, and cut it with ffmpeg at 512x512
  4. record per-crop status (method, box, ok/error) — never silently skip
  5. ffprobe duration/fps into a durations CSV (exact clipping for Stage 1)
  6. delete the native video once all its crops are attempted

The crop box is deterministic given the public release, so the benchmark
manifest stays reproducible without releasing any media.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from download_streams import S3_BASE, fetch  # noqa: E402

HEAD_IDX = list(range(0, 5))            # nose, eyes, ears
FACE_IDX = list(range(23, 91))          # 68 face landmarks
CONF_TH = 0.3
MARGIN = 2.0                            # face-size multiplier
OUT_SIZE = 512
MIN_BOX = 256                           # native px


def ffprobe_meta(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    st, fmt = j["streams"][0], j["format"]
    num, den = st["r_frame_rate"].split("/")
    return {"width": int(st["width"]), "height": int(st["height"]),
            "fps": float(num) / float(den),
            "duration": float(fmt["duration"])}


def face_box(kp: np.ndarray, box: np.ndarray, valid: np.ndarray,
             f0: int, f1: int, W: int, H: int) -> tuple[tuple, str]:
    """Fixed square (x, y, s) for frames [f0, f1); method tag."""
    f0 = max(0, min(f0, len(kp) - 1))
    f1 = max(f0 + 1, min(f1, len(kp)))
    pts = kp[f0:f1][:, HEAD_IDX + FACE_IDX, :]
    conf = pts[..., 2] >= CONF_TH
    centers, sizes = [], []
    for t in range(pts.shape[0]):
        p = pts[t][conf[t]]
        if len(p) >= 5:
            x0, y0 = p[:, 0].min(), p[:, 1].min()
            x1, y1 = p[:, 0].max(), p[:, 1].max()
            centers.append(((x0 + x1) / 2, (y0 + y1) / 2))
            sizes.append(max(x1 - x0, y1 - y0))
    if centers:
        cx = float(np.median([c[0] for c in centers]))
        cy = float(np.median([c[1] for c in centers]))
        s = float(np.median(sizes)) * MARGIN
        method = "face_kp"
    else:
        vb = box[f0:f1][valid[f0:f1]] if valid is not None else box[f0:f1]
        if len(vb):
            x0 = float(np.median(vb[:, 0])); y0 = float(np.median(vb[:, 1]))
            x1 = float(np.median(vb[:, 2])); y1 = float(np.median(vb[:, 3]))
            cx = (x0 + x1) / 2
            s = (x1 - x0) * 0.9
            cy = y0 + s / 2
            method = "person_box"
        else:
            s = W * 0.6
            cx, cy = W / 2, H * 0.25
            method = "fallback_frame"
    s = max(MIN_BOX, min(s, min(W, H)))
    x = min(max(cx - s / 2, 0), W - s)
    y = min(max(cy - s / 2, 0), H - s)
    return (int(round(x / 2) * 2), int(round(y / 2) * 2),
            int(round(s / 2) * 2)), method


def crop_one(native: Path, task: dict, meta: dict, kp, box, valid,
             out_dir: Path) -> dict:
    fid = task["file_id"]
    w0, w1 = float(task["w0"]), float(task["w1"])
    w1 = min(w1, meta["duration"])
    w0 = min(w0, max(0.0, w1 - 0.5))
    n_frames = len(kp) if kp is not None else int(meta["duration"] * meta["fps"])
    fps_npy = n_frames / meta["duration"]
    f0, f1 = int(w0 * fps_npy), int(np.ceil(w1 * fps_npy))

    if kp is not None:
        (x, y, s), method = face_box(kp, box, valid, f0, f1,
                                     meta["width"], meta["height"])
    else:
        s = int(meta["width"] * 0.6) // 2 * 2
        x, y = (meta["width"] - s) // 2, int(meta["height"] * 0.1)
        method = "no_keypoints"

    dest = out_dir / fid / f"{task['crop_id']}.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    rec = {"crop_id": task["crop_id"], "file_id": fid, "w0": w0, "w1": w1,
           "method": method, "box_x": x, "box_y": y, "box_s": s,
           "status": "", "bytes": 0}
    if dest.exists() and dest.stat().st_size > 0:
        rec["status"] = "cached"
        rec["bytes"] = dest.stat().st_size
        return rec
    tmp = dest.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{w0:.3f}", "-to", f"{w1:.3f}", "-i", str(native),
           "-vf", f"crop={s}:{s}:{x}:{y},scale={OUT_SIZE}:{OUT_SIZE}",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       timeout=600)
        tmp.replace(dest)
        rec["status"] = "ok"
        rec["bytes"] = dest.stat().st_size
    except subprocess.CalledProcessError as e:
        rec["status"] = "ffmpeg_error"
        rec["error"] = (e.stderr or "")[-300:]
        tmp.unlink(missing_ok=True)
    except subprocess.TimeoutExpired:
        rec["status"] = "timeout"
        tmp.unlink(missing_ok=True)
    return rec


def load_npy(raw: Path, label: str, split: str, feat: str, fid: str):
    """Load a boxes_and_keypoints npy, downloading it on demand."""
    p = raw / label / split / "boxes_and_keypoints" / feat / f"{fid}.npy"
    if not p.exists() or p.stat().st_size == 0:
        url = f"{S3_BASE}/{label}/{split}/boxes_and_keypoints/{feat}/{fid}.npy"
        st, _ = fetch(url, p)
        if st not in ("ok", "cached"):
            return None
    try:
        return np.load(p)
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--natives", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--status-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dl-workers", type=int, default=8)
    ap.add_argument("--keep-natives", action="store_true")
    args = ap.parse_args()

    tasks = [t for t in csv.DictReader(args.tasks.open())
             if int(t["batch"]) == args.batch]
    by_file: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_file[t["file_id"]].append(t)
    files = sorted(by_file)
    print(f"batch {args.batch}: {len(files)} files, {len(tasks)} crops",
          flush=True)

    meta_rows = {t["file_id"]: t for t in tasks}

    # 1) download natives for the whole batch up front
    def dl(fid):
        t = meta_rows[fid]
        url = f"{S3_BASE}/{t['label']}/{t['split']}/video/{fid}.mp4"
        return fid, *fetch(url, args.natives / f"{fid}.mp4")

    t0 = time.time()
    dl_status = {}
    with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
        for fut in as_completed([ex.submit(dl, f) for f in files]):
            fid, st, nb = fut.result()
            dl_status[fid] = st
    n_ok = sum(1 for s in dl_status.values() if s in ("ok", "cached"))
    print(f"natives: {n_ok}/{len(files)} in {time.time()-t0:.0f}s", flush=True)

    # 2) crop per file, then delete the native
    status_rows, dur_rows = [], []

    def process_file(fid: str) -> list[dict]:
        recs = []
        native = args.natives / f"{fid}.mp4"
        t = meta_rows[fid]
        if dl_status.get(fid) not in ("ok", "cached"):
            return [{"crop_id": x["crop_id"], "file_id": fid,
                     "status": f"native_{dl_status.get(fid)}"}
                    for x in by_file[fid]]
        try:
            meta = ffprobe_meta(native)
        except Exception as e:  # noqa: BLE001
            return [{"crop_id": x["crop_id"], "file_id": fid,
                     "status": f"ffprobe_error:{type(e).__name__}"}
                    for x in by_file[fid]]
        dur_rows.append({"file_id": fid, "duration_s": meta["duration"],
                         "fps": round(meta["fps"], 3),
                         "width": meta["width"], "height": meta["height"]})
        kp = load_npy(args.raw, t["label"], t["split"], "keypoints", fid)
        box = load_npy(args.raw, t["label"], t["split"], "box", fid)
        valid = load_npy(args.raw, t["label"], t["split"], "is_valid_box", fid)
        for task in by_file[fid]:
            recs.append(crop_one(native, task, meta, kp, box, valid, args.out))
        if not args.keep_natives:
            native.unlink(missing_ok=True)
        return recs

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(process_file, f) for f in files]):
            status_rows.extend(fut.result())
            done += 1
            if done % 10 == 0:
                print(f"  files {done}/{len(files)} | crops {len(status_rows)}",
                      flush=True)

    args.status_dir.mkdir(parents=True, exist_ok=True)
    sp = args.status_dir / f"crop_status_batch{args.batch:03d}.csv"
    with sp.open("w", newline="") as f:
        fields = ["crop_id", "file_id", "w0", "w1", "method",
                  "box_x", "box_y", "box_s", "status", "bytes", "error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(status_rows)
    dp = args.status_dir / f"durations_batch{args.batch:03d}.csv"
    with dp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_id", "duration_s", "fps",
                                          "width", "height"])
        w.writeheader()
        w.writerows(dur_rows)

    from collections import Counter
    cnt = Counter(r["status"] for r in status_rows)
    methods = Counter(r.get("method") for r in status_rows if r.get("method"))
    print(f"batch {args.batch} DONE in {time.time()-t0:.0f}s: "
          f"{dict(cnt)} methods={dict(methods)}", flush=True)
    bad = sum(v for k, v in cnt.items() if k not in ("ok", "cached"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
