#!/usr/bin/env python3
"""OmniHead's labels as TEXT for the describer (variant "labels as text"; the tokens of make_oh_features.py did not help).
For every core event with OmniHead predictions (one prediction for every second frame from 2 s before the annotated start to the annotated
end; data/facedyn/oh/<event>.npz) the predictions are summarised by fixed rules, with OmniHead's own decision rules and no tuned threshold:
  head movement   share of the frames whose most probable gesture class is nod / shake / tilt / turn / up-down (the class "none" is not listed);
  expression      share of the frames whose most probable expression is each of the 8 classes; classes with at least 10% are listed;
  action units    share of the frames in which the unit's probability exceeds 0.5; units with at least 10% are listed, by OmniHead's names;
  blinks          number of times the blink probability rises above 0.65 (the threshold of OmniHead's own `is_blinking`);
  valence, arousal  mean over the frames, one decimal.
The summary is one line of text that is placed after the transcript in the prompt (train_vl2.py / eval_vl2.py --oh-text). The template was
fixed before any model was trained with it. Shares are rounded to 10%.
 out: manifests/oh_text.parquet (event_id, oh_text, n_frames)
  make_oh_text.py [--show 5]"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd
from analysis_common import R

ROOT = R.parent; G = ["none", "nod", "shake", "tilt", "turn", "up-down"]; E = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise", "other"]
AU = ["inner brow raiser", "outer brow raiser", "brow lowerer", "cheek raiser", "lid tightener", "upper lip raiser", "lip corner puller", "lip corner depressor", "lip tightener", "lip pressor", "lips part", "jaw drop"]
sm = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True))); sg = lambda x: 1.0 / (1.0 + np.exp(-x)); pct = lambda v: int(round(10 * float(v))) * 10

def text(z) -> str:
    g = sm(z["d_head_gesture"]).argmax(1); ex = sm(z["d_expression"]).argmax(1); au = sg(z["d_action_unit"]) > 0.5; bl = sm(z["d_blink"])[:, 1] > 0.65; va = np.tanh(z["d_valence_arousal"]).mean(0)
    head = ", ".join(f"{G[i]} {pct((g == i).mean())}%" for i in range(1, 6) if pct((g == i).mean()) > 0) or "none"
    expr = ", ".join(f"{E[i]} {pct((ex == i).mean())}%" for i in np.argsort(-np.bincount(ex, minlength=8)) if pct((ex == i).mean()) >= 10)
    aus = ", ".join(f"{AU[i]} {pct(au[:, i].mean())}%" for i in range(12) if pct(au[:, i].mean()) >= 10) or "none"
    blinks = int((bl[1:] & ~bl[:-1]).sum() + int(bl[0]))
    return f"Automatic analysis of the TARGET's head and face (share of the analysed frames; it can be wrong): head movement: {head}; expression: {expr}; action units: {aus}; blinks: {blinks}; valence {va[0]:+.1f}, arousal {va[1]:+.1f}."

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--show", type=int, default=0); a = ap.parse_args()
    d = pd.read_parquet(R / "manifests/facedyn_data.parquet"); d = d[d.has_frames].sort_values("event_id"); rows = []
    for e in d.event_id:
        f = ROOT / "data/facedyn/oh" / f"{e}.npz"; z = np.load(f, allow_pickle=True) if f.exists() else None
        ok = z is not None and "d_head_gesture" in z and len(z["dense_frame"]) > 0
        rows.append({"event_id": e, "oh_text": text(z) if ok else "Automatic analysis of the TARGET's head and face: not available.", "n_frames": int(len(z["dense_frame"])) if ok else 0})
    o = pd.DataFrame(rows); o.to_parquet(R / "manifests/oh_text.parquet", index=False)
    print(len(o), "events;", int((o.n_frames == 0).sum()), "without predictions; words per text: median", int(o.oh_text.str.split().str.len().median()), "max", int(o.oh_text.str.split().str.len().max()))
    for k in ("nod", "shake", "happy", "lip corner puller", "inner brow raiser"): print(f"   texts that mention '{k}': {o.oh_text.str.contains(k + ' ').mean():.3f}")
    if a.show:
        dd = d.set_index("event_id")
        for r in o.sample(a.show, random_state=0).itertuples(): print("\n", r.oh_text, "\n   observer:", str(dd.loc[r.event_id, "behaviour"])[:160])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
