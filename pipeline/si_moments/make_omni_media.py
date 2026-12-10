#!/usr/bin/env python3
"""Arm 11 media prep: per-event clips for the omni-model zero-shot baseline.

For every event, two clips over the causal window (ends at canon_end,
starts at canon_start - 5 s, capped at 30 s, per the baselines' L = 5):

  solo/<event_id>.mp4   target upper-body clip + target audio (mono)
  dyad/<event_id>.mp4   target LEFT, partner RIGHT (hstack), stereo audio
                        with target on the left channel, partner right
                        ("stacked dyad video with both audio tracks")

Sources: the window-cut upper-body 720p clips (video) and the released
denoised WAVs (audio, sliced at absolute times). Idempotent; sharded.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

L_HIST = 5.0
MAX_S = 30.0


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   timeout=300)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment-table", type=Path, required=True)
    ap.add_argument("--manifests", type=Path, required=True)
    ap.add_argument("--upperbody", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--acq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    df = pd.read_parquet(args.moment_table)
    df = df[df["canon_start"].notna()].reset_index(drop=True)
    cmap = {(r.event_id, r.role): r.crop_id for r in
            pd.read_csv(args.manifests / "crop_map.csv").itertuples(False)}
    tasks_csv = {t["crop_id"]: t for t in
                 csv.DictReader((args.manifests / "crop_tasks.csv").open())}
    acq = {r["file_id"]: r for r in csv.DictReader(args.acq.open())}

    events = [ev for i, ev in df.iterrows() if i % args.n_shards == args.shard]
    (args.out / "solo").mkdir(parents=True, exist_ok=True)
    (args.out / "dyad").mkdir(parents=True, exist_ok=True)
    print(f"shard {args.shard}/{args.n_shards}: {len(events)} events",
          flush=True)

    def wav_path(fid: str) -> Path:
        r = acq[fid]
        return args.raw / r["label"] / r["split"] / "audio" / f"{fid}.wav"

    def process(ev) -> dict:
        eid = ev.event_id
        tcid = cmap.get((eid, "target"))
        pcid = cmap.get((eid, "partner"))
        if not tcid:
            return {"event_id": eid, "status": "no_crop"}
        w0 = float(tasks_csv[tcid]["w0"])
        end = float(ev.canon_end)
        start = max(float(ev.canon_start) - L_HIST, end - MAX_S, w0)
        dur = max(end - start, 1.0)
        vt0 = start - w0                       # offset into the window clip
        t_ub = args.upperbody / ev.target_file_id / f"{tcid}.mp4"
        t_wav = wav_path(ev.target_file_id)
        solo = args.out / "solo" / f"{eid}.mp4"
        dyad = args.out / "dyad" / f"{eid}.mp4"
        res = {"event_id": eid, "status": "ok"}
        try:
            if not (solo.exists() and solo.stat().st_size > 0):
                if t_wav.exists() and t_wav.stat().st_size > 1024:
                    run(["ffmpeg", "-y", "-loglevel", "error",
                         "-ss", f"{vt0:.3f}", "-t", f"{dur:.3f}", "-i", str(t_ub),
                         "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(t_wav),
                         "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                         "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
                         "-b:a", "96k", "-shortest", str(solo)])
                else:
                    run(["ffmpeg", "-y", "-loglevel", "error",
                         "-ss", f"{vt0:.3f}", "-t", f"{dur:.3f}", "-i", str(t_ub),
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                         "-an", str(solo)])
                    res["status"] = "solo_noaudio"
            if pcid and not (dyad.exists() and dyad.stat().st_size > 0):
                p_ub = args.upperbody / ev.partner_file_id / f"{pcid}.mp4"
                p_wav = wav_path(ev.partner_file_id)
                if p_ub.exists() and t_wav.exists() and p_wav.exists() \
                        and p_wav.stat().st_size > 1024:
                    run(["ffmpeg", "-y", "-loglevel", "error",
                         "-ss", f"{vt0:.3f}", "-t", f"{dur:.3f}", "-i", str(t_ub),
                         "-ss", f"{vt0:.3f}", "-t", f"{dur:.3f}", "-i", str(p_ub),
                         "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(t_wav),
                         "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(p_wav),
                         "-filter_complex",
                         "[0:v][1:v]hstack=inputs=2[v];"
                         "[2:a][3:a]amerge=inputs=2[a]",
                         "-map", "[v]", "-map", "[a]", "-ac", "2",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                         "-c:a", "aac", "-b:a", "128k", "-shortest", str(dyad)])
                else:
                    res["status"] = "dyad_missing_src"
        except subprocess.CalledProcessError:
            res["status"] = "ffmpeg_error"
        except subprocess.TimeoutExpired:
            res["status"] = "timeout"
        return res

    rows, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(process, ev) for ev in events]):
            rows.append(fut.result())
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(events)} | {time.time()-t0:.0f}s",
                      flush=True)

    out = args.manifests / f"omni_media_status_{args.shard}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "status"])
        w.writeheader()
        w.writerows(rows)
    print(f"DONE in {time.time()-t0:.0f}s: "
          f"{dict(Counter(r['status'] for r in rows))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
