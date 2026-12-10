#!/usr/bin/env python3
"""Stage 2d: upper-body 720p clips for every crop window (proposal section 5:
"plus an upper-body 720p clip").

Cuts the same (file_id, w0, w1) windows as the face crops, but from the local
720p re-encodes in seamless_minimal/ (full-frame portrait = upper-body view).
Falls back to downscaling the native S3 video when no local copy exists.
Status recorded per clip; no audio (WAVs are the audio source of truth).
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from download_streams import S3_BASE, fetch  # noqa: E402


def index_local(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in root.rglob("*.mp4")}


def to_720p(src: Path, dest: Path) -> bool:
    """The 720p intermediate of a native video: height 720, libx264, preset fast, CRF 23, source pixel format (10 bit), as the local 720p copies
    from which the clips of the paper were cut. Checked on one recording: same size, frame count and bit rate, PSNR 51 dB against the local copy."""
    tmp = dest.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600); tmp.replace(dest); return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        tmp.unlink(missing_ok=True); return False


def cut(src: Path, w0: float, w1: float, dest: Path, scale_720: bool) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {"status": "cached", "bytes": dest.stat().st_size}
    tmp = dest.with_suffix(".tmp.mp4")
    vf = ["-vf", "scale=-2:1280"] if scale_720 else []
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{w0:.3f}", "-to", f"{w1:.3f}", "-i", str(src),
           *vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       timeout=600)
        tmp.replace(dest)
        return {"status": "ok", "bytes": dest.stat().st_size}
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        return {"status": "ffmpeg_error", "error": (e.stderr or "")[-200:]}
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        return {"status": "timeout"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--local-root", type=Path, default=None, help="optional folder with existing 720p copies of the videos; without it every native video is downloaded and transcoded to 720p first")
    ap.add_argument("--natives", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--status-out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    tasks = list(csv.DictReader(args.tasks.open()))
    local = index_local(args.local_root) if args.local_root and args.local_root.exists() else {}
    print(f"{len(tasks)} windows; {len(local)} local 720p files", flush=True)

    by_file: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_file[t["file_id"]].append(t)

    rows: list[dict] = []
    t0 = time.time()

    def process(fid: str) -> list[dict]:
        out = []
        src, scale, fallback = local.get(fid), False, False
        if src is None:
            t = by_file[fid][0]
            url = f"{S3_BASE}/{t['label']}/{t['split']}/video/{fid}.mp4"
            native = args.natives / f"{fid}.mp4"
            st, _ = fetch(url, native)
            if st in ("ok", "cached") and native.stat().st_size > 4096:
                mid = args.natives / f"{fid}.720p.mp4"   # same two encodes as with a local 720p copy: native -> 720p intermediate -> window clip
                if (mid.exists() and mid.stat().st_size > 4096) or to_720p(native, mid):
                    src, scale, fallback = mid, False, True
        for t in by_file[fid]:
            dest = args.out / fid / f"{t['crop_id']}.mp4"
            if src is None:
                rec = {"status": "no_source"}
            else:
                rec = cut(src, float(t["w0"]), float(t["w1"]), dest, scale)
            rec.update({"crop_id": t["crop_id"], "file_id": fid,
                        "source": "native" if fallback else "local720p"})
            out.append(rec)
        if fallback:
            (args.natives / f"{fid}.mp4").unlink(missing_ok=True); (args.natives / f"{fid}.720p.mp4").unlink(missing_ok=True)
        return out

    from concurrent.futures import ThreadPoolExecutor, as_completed
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(process, f) for f in sorted(by_file)]):
            rows.extend(fut.result())
            done += 1
            if done % 100 == 0:
                print(f"  files {done}/{len(by_file)} | clips {len(rows)} | "
                      f"{time.time()-t0:.0f}s", flush=True)

    args.status_out.parent.mkdir(parents=True, exist_ok=True)
    with args.status_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop_id", "file_id", "source",
                                          "status", "bytes", "error"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cnt = Counter(r["status"] for r in rows)
    print(f"DONE in {time.time()-t0:.0f}s: {dict(cnt)}", flush=True)
    return 1 if any(k not in ("ok", "cached") for k in cnt) else 0


if __name__ == "__main__":
    sys.exit(main())
