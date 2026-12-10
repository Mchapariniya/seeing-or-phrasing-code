#!/usr/bin/env python3
"""Scores of the letter readout with the answer start "Answer:" for the Gemma rows (results/vl2/<tag>/letter_ans.csv, written by letter_start_gemma.py),
beside the readout without an answer start (letter.csv of the same rows). Per row: accuracy (mean over both option orders and the three distractors,
as in score_vl2.py) and the share of the first-token probability on the two letters. Paired differences by moment with the cluster bootstrap over
components of score_vl2.py (2,000 draws): body minus blank frames without tuning, for each seed and for the average over the three seeds; tuned minus
not tuned. Written to results/vl2/letter_ans_rot0.json; rows that are not complete are reported and left out.     python letter_ans_score.py"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from analysis_common import R
from score_vl2 import boot

SEEDS = ("", "_s43", "_s44"); BASE, BASEBLANK = "g31base_rot0_eval", "g31baseblank_rot0_eval"
TAGS = [BASE, BASEBLANK] + [f"g31{k}{s}_rot0_eval" for s in SEEDS for k in ("blank", "body")]

def load(tag: str, name: str, test: list[str]):
    f = R / "results/vl2" / tag / name
    if not f.exists(): return None
    l = pd.read_csv(f).drop_duplicates(["event_id", "d_rank", "order"]); l = l[l.event_id.isin(test)]
    if l.event_id.nunique() < 0.95 * len(test): print("incomplete", tag, name, l.event_id.nunique()); return None
    return pd.DataFrame({"acc": l.groupby(["event_id", "d_rank"]).a.mean().groupby("event_id").mean(), "mass": l.groupby("event_id").ab_mass.mean()})

def main() -> int:
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    comp_all = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id; rng = np.random.default_rng(0)
    mean = lambda c: float(np.nanmean(c["x"])); res = {"_n_test": len(test), "_start": "Answer:"}; A, O = {}, {}
    for t in TAGS:
        a, o = load(t, "letter_ans.csv", test), load(t, "letter.csv", test)
        if a is not None: A[t] = a
        if o is not None: O[t] = o
        r = {}
        for nm, x in (("answer_start", a), ("no_start", o)):
            if x is None: continue
            comp = comp_all.reindex(x.index).to_numpy(); r[nm] = {"n": int(len(x)), "acc": boot({"x": x.acc.to_numpy(float)}, comp, mean, 2000, rng), "mass": float(x.mass.mean())}
        res[t] = r; print(f"{t:26s} " + " | ".join(f"{nm}: acc {v['acc'][0]:.3f} [{v['acc'][1]:.3f}, {v['acc'][2]:.3f}] mass {v['mass']:.3f} n {v['n']}" for nm, v in r.items()))
    def diff(name, xs, ys, src):
        """paired difference of the per-moment averages of the rows xs and ys (averages over seeds where several rows are given)"""
        if not all(t in src for t in xs + ys): print("skipped (rows missing):", name); return
        ix = sorted(set.intersection(*[set(src[t].index) for t in xs + ys])); comp = comp_all.reindex(ix).to_numpy()
        a = np.mean([src[t].acc.reindex(ix).to_numpy(float) for t in xs], 0); b = np.mean([src[t].acc.reindex(ix).to_numpy(float) for t in ys], 0)
        res[name] = {"n": len(ix), "a": float(np.nanmean(a)), "b": float(np.nanmean(b)), "d": boot({"x": a - b}, comp, mean, 2000, rng)}
        print(f"{name:58s} {res[name]['a']:.3f} - {res[name]['b']:.3f} = {res[name]['d'][0]:+.3f} [{res[name]['d'][1]:+.3f}, {res[name]['d'][2]:+.3f}]  n {len(ix)}")
    bodies, blanks = [f"g31body{s}_rot0_eval" for s in SEEDS], [f"g31blank{s}_rot0_eval" for s in SEEDS]
    for src, lab in ((A, "answer_start"), (O, "no_start")):
        diff(f"{lab}: not tuned, body - blank", [BASE], [BASEBLANK], src)
        for s, x, y in zip(SEEDS, bodies, blanks): diff(f"{lab}: tuned{s or '_s42'}, body - blank", [x], [y], src)
        diff(f"{lab}: tuned, three seeds, body - blank", bodies, blanks, src)
        diff(f"{lab}: body frames, tuned (three seeds) - not tuned", bodies, [BASE], src)
        diff(f"{lab}: blank frames, tuned (three seeds) - not tuned", blanks, [BASEBLANK], src)
        diff(f"{lab}: body frames, tuned (first seed) - not tuned", bodies[:1], [BASE], src)
    for t in TAGS:      # the same row under the two readouts
        if t in A and t in O:
            ix = sorted(set(A[t].index) & set(O[t].index)); comp = comp_all.reindex(ix).to_numpy(); d = A[t].acc.reindex(ix).to_numpy(float) - O[t].acc.reindex(ix).to_numpy(float)
            res[f"{t}: answer_start - no_start"] = {"n": len(ix), "d": boot({"x": d}, comp, mean, 2000, rng)}; print(f"{t:26s} answer start - no start: {res[f'{t}: answer_start - no_start']['d'][0]:+.3f} [{res[f'{t}: answer_start - no_start']['d'][1]:+.3f}, {res[f'{t}: answer_start - no_start']['d'][2]:+.3f}]")
    out = R / "results/vl2/letter_ans_rot0.json"; out.write_text(json.dumps(res, indent=1)); print("written", out); return 0

if __name__ == "__main__":
    raise SystemExit(main())
