#!/usr/bin/env python3
"""FaceDyn step 2: the data table for the behaviour-and-state description task.
One row per core event: fold (existing component-disjoint folds; 5-fold cross-fitting: train on four, evaluate on the fifth),
instruction (one of five fixed phrasings, chosen by a hash of the event id), transcript of the input window, and the target
text 'Behaviour: <observer 3P-V text>\\nState: <observer 3P-IS text>'. Frames come from make_face_track.py.
Output: manifests/facedyn_data.parquet"""
from __future__ import annotations
import zlib
import pandas as pd
from omni_core import R, Events, clean

INSTRUCTIONS = [
    "Describe the visible behaviour of the TARGET person during the marked moment, then name the internal state an observer would attribute to them.",
    "What does the TARGET person visibly do during the marked moment, and what internal state would an observer read from it?",
    "Give a description of the TARGET person's movements, gestures, facial expressions and gaze during the marked moment, followed by their internal state as an observer would see it.",
    "Look at the TARGET person during the marked moment. First describe their visible behaviour, then state how they appear to feel or think.",
    "Report the TARGET person's observable behaviour during the marked moment and the internal state it suggests to an observer.",
]
FORMAT = "Answer in exactly this form:\nBehaviour: <one or two sentences>\nState: <one sentence>"

def main() -> int:
    ev = Events(); ce = ev.ce[ev.ce.core]; rows = []
    for eid, r in ce.iterrows():
        x = ev.info(eid); f = R / "data/facedyn/frames" / f"{eid}.npz"
        rows.append({"event_id": eid, "fold": int(r.fold), "condition": r.condition, "vendor": r.vendor, "component_id": r.component_id, "vad_state": r.vad_state,
                     "paired_1p_3p": bool(r.paired_1p_3p), "instruction": INSTRUCTIONS[zlib.crc32(eid.encode()) % len(INSTRUCTIONS)], "format": FORMAT,
                     "transcript": x["transcript"], "behaviour": clean(r.text_3p_v), "state": clean(r.text_3p_is),
                     "target": f"Behaviour: {clean(r.text_3p_v)}\nState: {clean(r.text_3p_is)}", "frames": str(f), "has_frames": f.exists()})
    d = pd.DataFrame(rows); d.to_parquet(R / "pipeline/manifests/facedyn_data.parquet", index=False)
    print("rows", len(d), "| per fold", d.groupby("fold").size().to_dict(), "| frames present", int(d.has_frames.sum()),
          "| target words median", int(d.target.str.split().str.len().median()), "| transcript words median", int(d.transcript.str.split().str.len().median()))
    print("example target:\n" + d.target.iloc[0])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
