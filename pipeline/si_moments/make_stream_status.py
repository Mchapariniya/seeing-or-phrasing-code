#!/usr/bin/env python3
"""Stage 2c: per-file stream availability + consolidated durations.

Scans the downloaded raw streams for empty-at-source files (valid container
headers but no payload: tiny WAV/NPY/JSONL), merges the per-batch ffprobe
duration CSVs and the face-crop statuses, and writes:

  stream_status.csv   file_id x stream -> ok | empty_source | missing
  durations.csv       file_id, duration_s, fps, width, height
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

# empty-payload thresholds per extension (headers only)
MIN_BYTES = {".wav": 1024, ".npy": 160, ".jsonl": 3, ".json": 3, ".mp4": 4096}

STREAMS = {
    "audio": ("audio", ".wav"),
    "vad": ("metadata/vad", ".jsonl"),
    "transcript": ("metadata/transcript", ".jsonl"),
    "keypoints": ("boxes_and_keypoints/keypoints", ".npy"),
    "box": ("boxes_and_keypoints/box", ".npy"),
    "smplh_body": ("smplh/body_pose", ".npy"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--acq", type=Path, required=True)
    ap.add_argument("--crop-status-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    acq = list(csv.DictReader(args.acq.open()))
    rows = []
    bad = defaultdict(list)
    for r in acq:
        fid, label, split = r["file_id"], r["label"], r["split"]
        for stream, (sub, ext) in STREAMS.items():
            p = args.raw / label / split / sub / f"{fid}{ext}"
            if not p.exists():
                st = "missing"
            elif p.stat().st_size < MIN_BYTES[ext]:
                st = "empty_source"
            else:
                st = "ok"
            if st != "ok":
                bad[fid].append(f"{stream}:{st}")
            rows.append({"file_id": fid, "stream": stream, "status": st,
                         "bytes": p.stat().st_size if p.exists() else 0})

    # face-crop outcomes count as the video-stream status
    crop_ok = defaultdict(int)
    crop_bad = defaultdict(int)
    for f in sorted(args.crop_status_dir.glob("crop_status_batch*.csv")):
        for cr in csv.DictReader(f.open()):
            if cr["status"] in ("ok", "cached"):
                crop_ok[cr["file_id"]] += 1
            else:
                crop_bad[cr["file_id"]] += 1
    for r in acq:
        fid = r["file_id"]
        if crop_bad.get(fid):
            st = "empty_source" if not crop_ok.get(fid) else "partial"
            bad[fid].append(f"face_crop:{st}")
        rows.append({"file_id": fid, "stream": "face_crop",
                     "status": ("ok" if crop_ok.get(fid) and not crop_bad.get(fid)
                                else "empty_source" if not crop_ok.get(fid)
                                else "partial"),
                     "bytes": crop_ok.get(fid, 0)})

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "stream_status.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_id", "stream", "status", "bytes"])
        w.writeheader()
        w.writerows(rows)

    durs = {}
    for f in sorted(args.crop_status_dir.glob("durations_batch*.csv")):
        for dr in csv.DictReader(f.open()):
            durs[dr["file_id"]] = dr
    with (args.out / "durations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_id", "duration_s", "fps",
                                          "width", "height"])
        w.writeheader()
        w.writerows(sorted(durs.values(), key=lambda d: d["file_id"]))

    print(f"files scanned: {len(acq)}; with defective streams: {len(bad)}")
    for fid, probs in sorted(bad.items()):
        print(f"  {fid}: {', '.join(sorted(set(probs)))}")
    print(f"durations collected: {len(durs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
