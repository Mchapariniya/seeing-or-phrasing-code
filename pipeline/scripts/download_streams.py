#!/usr/bin/env python3
"""Download Seamless Interaction streams from Meta's public S3 mirror.

Fetches, for every file in an acquisition manifest, the streams that the
local `seamless_minimal` build dropped: raw annotation JSONs, VAD, word-level
transcripts, denoised WAV audio, SMPL-H and 2D-keypoint features (and, as
separate opt-in groups, Imitator movement features and native-res video).

Per-stream retrieval status is recorded explicitly (proposal §5, builder
change #3: "record per-stream status instead of silently skipping").

Layout mirrors S3:  <out>/<label>/<split>/<group>/<feature>/<file_id>.<ext>

Idempotent and resumable: existing non-empty files are skipped.

Usage:
  python download_streams.py --manifest acquisition_filelist.csv \
      --out /path/to/raw --groups annotations,metadata --workers 16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3_BASE = "https://dl.fbaipublicfiles.com/seamless_interaction"

SMPLH_FEATURES = [
    "body_pose", "global_orient", "is_valid",
    "left_hand_pose", "right_hand_pose", "translation",
]
BOX_KP_FEATURES = ["box", "is_valid_box", "keypoints"]
MOVEMENT_FEATURES = [
    "EmotionArousalToken", "emotion_valence", "EmotionValenceToken",
    "expression", "FAUToken", "frame_latent", "FAUValue", "gaze_encodings",
    "alignment_head_rotation", "head_encodings", "alignment_translation",
    "hypernet_features", "emotion_arousal", "is_valid", "emotion_scores",
]
ANNOTATION_TYPES_3P = ["3P-IS", "3P-R", "3P-V"]
ANNOTATION_TYPES_1P = ["1P-IS", "1P-R"]


def tasks_for_row(row: dict, groups: set[str]) -> list[tuple[str, str, str]]:
    """Yield (url, relpath, stream_key) for one filelist row."""
    fid, label, split = row["file_id"], row["label"], row["split"]
    base = f"{S3_BASE}/{label}/{split}"
    rel = f"{label}/{split}"
    out: list[tuple[str, str, str]] = []

    if "annotations" in groups:
        types = []
        if row.get("has_annotation_3p") == "1":
            types += ANNOTATION_TYPES_3P
        if row.get("has_annotation_1p") == "1":
            types += ANNOTATION_TYPES_1P
        for t in types:
            out.append((f"{base}/annotations/{t}/{fid}.json",
                        f"{rel}/annotations/{t}/{fid}.json", f"ann:{t}"))

    if "metadata" in groups:
        for t in ("vad", "transcript"):
            out.append((f"{base}/metadata/{t}/{fid}.jsonl",
                        f"{rel}/metadata/{t}/{fid}.jsonl", f"meta:{t}"))

    if "audio" in groups:
        out.append((f"{base}/audio/{fid}.wav",
                    f"{rel}/audio/{fid}.wav", "audio:wav"))

    if "smplh" in groups:
        for ftr in SMPLH_FEATURES:
            out.append((f"{base}/smplh/{ftr}/{fid}.npy",
                        f"{rel}/smplh/{ftr}/{fid}.npy", f"smplh:{ftr}"))

    if "keypoints" in groups:
        for ftr in BOX_KP_FEATURES:
            out.append((f"{base}/boxes_and_keypoints/{ftr}/{fid}.npy",
                        f"{rel}/boxes_and_keypoints/{ftr}/{fid}.npy", f"kp:{ftr}"))

    if "movement" in groups and row.get("has_imitator_movement") == "1":
        for ftr in MOVEMENT_FEATURES:
            out.append((f"{base}/movement/{ftr}/{fid}.npy",
                        f"{rel}/movement/{ftr}/{fid}.npy", f"mov:{ftr}"))

    if "video" in groups:
        out.append((f"{base}/video/{fid}.mp4",
                    f"{rel}/video/{fid}.mp4", "video:mp4"))

    return out


_print_lock = threading.Lock()
_counts = {"ok": 0, "cached": 0, "missing": 0, "failed": 0, "bytes": 0}


def fetch(url: str, dest: Path, retries: int = 4) -> tuple[str, int]:
    """Return (status, bytes): ok | cached | missing | failed."""
    if dest.exists() and dest.stat().st_size > 0:
        return "cached", dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    last = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "seamless-dl/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as f:
                n = 0
                while True:
                    chunk = resp.read(4 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    n += len(chunk)
            tmp.replace(dest)
            return "ok", n
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):          # S3 returns 403 for absent keys
                tmp.unlink(missing_ok=True)
                return "missing", 0
            last = f"http{e.code}"
        except Exception as e:  # noqa: BLE001
            last = type(e).__name__
        tmp.unlink(missing_ok=True)
        time.sleep(min(2 ** attempt, 30))
    return f"failed:{last}", 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--groups", required=True,
                    help="comma list: annotations,metadata,audio,smplh,keypoints,movement,video")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--status-out", type=Path, default=None)
    ap.add_argument("--movement-features", default=None,
                    help="comma list restricting the movement group "
                         "(default: all 15 features)")
    args = ap.parse_args()

    if args.movement_features:
        MOVEMENT_FEATURES[:] = args.movement_features.split(",")
    groups = set(args.groups.split(","))
    rows = list(csv.DictReader(args.manifest.open()))
    tasks: list[tuple[str, str, str, str]] = []  # url, rel, stream, fid
    for r in rows:
        for url, rel, stream in tasks_for_row(r, groups):
            tasks.append((url, rel, stream, r["file_id"]))

    print(f"{len(rows)} files -> {len(tasks)} transfer tasks; groups={sorted(groups)}",
          flush=True)

    status_rows: list[dict] = []
    t0 = time.time()

    def work(task):
        url, rel, stream, fid = task
        st, nbytes = fetch(url, args.out / rel)
        with _print_lock:
            key = st.split(":")[0] if st.startswith("failed") else st
            _counts[key] = _counts.get(key, 0) + 1
            _counts["bytes"] += nbytes
            done = _counts["ok"] + _counts["cached"] + _counts["missing"] + \
                sum(v for k, v in _counts.items() if k.startswith("failed"))
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} | {_counts['bytes']/1e9:.1f} GB | "
                      f"{el:.0f}s | ok={_counts['ok']} cached={_counts['cached']} "
                      f"missing={_counts['missing']}", flush=True)
        return {"file_id": fid, "stream": stream, "status": st,
                "bytes": nbytes, "path": rel}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(work, t) for t in tasks]):
            status_rows.append(fut.result())

    status_path = args.status_out or (args.out / "download_status.csv")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    new = not status_path.exists()
    with status_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_id", "stream", "status", "bytes", "path"])
        if new:
            w.writeheader()
        w.writerows(status_rows)

    n_failed = sum(1 for r in status_rows if r["status"].startswith("failed"))
    print(f"DONE in {time.time()-t0:.0f}s: {json.dumps(_counts)}; "
          f"failed={n_failed}; status -> {status_path}", flush=True)
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
