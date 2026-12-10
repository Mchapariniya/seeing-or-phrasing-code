#!/usr/bin/env python3
"""Stage 2a: build the face-crop task list from the moment table.

One crop task = one (file_id, w0, w1): the padded canonical window of an
event, cut for ONE person. Each event needs two crops over the identical
window — the target's and the partner's — and crops are deduplicated across
events by (file_id, window), so a span annotated for both partners is cut
once per person, not twice.

Window padding covers every setting the proposal sweeps: causal history
L in {0,2,5,10} s before the span and the offline extension (+L after), so
pad = 10 s on both sides. Workers clamp to the real video duration.

Outputs
  crop_tasks.csv   crop_id, file_id, label, split, w0, w1, batch
  crop_map.csv     event_id, role (target|partner), crop_id
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

PAD_S = 10.0


def crop_id(fid: str, w0: float, w1: float) -> str:
    return f"{fid}_{int(round(w0*1000)):08d}_{int(round(w1*1000)):08d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment-table", type=Path, required=True)
    ap.add_argument("--acq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-batches", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_parquet(args.moment_table)
    acq = {r["file_id"]: r for r in csv.DictReader(args.acq.open())}

    tasks: dict[str, dict] = {}
    mapping: list[dict] = []
    n_skipped = 0
    for _, ev in df.iterrows():
        if ev["canon_start"] is None or pd.isna(ev["canon_start"]):
            n_skipped += 1
            continue
        w0 = max(0.0, float(ev["canon_start"]) - PAD_S)
        w1 = float(ev["canon_end"]) + PAD_S
        for role, fid in (("target", ev["target_file_id"]),
                          ("partner", ev["partner_file_id"])):
            if not fid or fid not in acq:
                continue
            cid = crop_id(fid, w0, w1)
            row = acq[fid]
            tasks.setdefault(cid, {
                "crop_id": cid, "file_id": fid,
                "label": row["label"], "split": row["split"],
                "w0": round(w0, 3), "w1": round(w1, 3),
            })
            mapping.append({"event_id": ev["event_id"], "role": role,
                            "crop_id": cid})

    # batch by file so each native video is downloaded exactly once
    files = sorted({t["file_id"] for t in tasks.values()})
    file_batch = {f: i % args.n_batches
                  for i, f in enumerate(files)}
    for t in tasks.values():
        t["batch"] = file_batch[t["file_id"]]

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "crop_tasks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop_id", "file_id", "label",
                                          "split", "w0", "w1", "batch"])
        w.writeheader()
        w.writerows(sorted(tasks.values(), key=lambda t: t["crop_id"]))
    with (args.out / "crop_map.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "role", "crop_id"])
        w.writeheader()
        w.writerows(mapping)

    secs = sum(t["w1"] - t["w0"] for t in tasks.values())
    print(f"events: {len(df)} (skipped invalid: {n_skipped})")
    print(f"crop tasks: {len(tasks)} over {len(files)} files, "
          f"{args.n_batches} batches, total {secs/3600:.1f} h of footage")
    print(f"event-role mappings: {len(mapping)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
