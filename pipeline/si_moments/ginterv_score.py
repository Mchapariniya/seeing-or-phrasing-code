#!/usr/bin/env python3
"""Cue F1 by body region for the test-time replacements on the tuned Gemma body-frame model (4 Dec 2026), with the functions of cue_extras.py and
score_vl2.py (same cue groups, same cluster bootstrap over components). Written to its own file, results/vl2/ginterv_regions_rot0.json, so that the
result files of the earlier analyses stay as they are. The overall measures of the same runs come from
  score_vl2.py --tags <runs> --base g31body_rot0_eval,g31blank_rot0_eval --out score_ginterv_rot0.json
  python ginterv_score.py"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from analysis_common import R
from score_vl2 import boot, prf
from cue_extras import GROUPS, counts, keys

OWN, CTL = "g31body_rot0_eval", "g31blank_rot0_eval"
KINDS = ("blank", "swap", "person", "static", "shuffle")
TAGS = [OWN, CTL] + [f"g31body_body{k}_rot0_eval" for k in KINDS]
PAIRS = [(f"g31body_body{k}_rot0_eval", OWN) for k in KINDS] + [(f"g31body_body{k}_rot0_eval", CTL) for k in ("blank", "person")] + [(OWN, CTL)]

def main() -> int:
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    comp_all = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id; rng = np.random.default_rng(0)
    ref = pd.read_parquet(R / "manifests/cues_3pv.parquet").drop_duplicates("event_id", keep="last").set_index("event_id"); G = {}
    for t in TAGS:
        f = R / "results/vl2" / t / "gen_cues.parquet"
        if not f.exists(): print("missing", t); continue
        g = pd.read_parquet(f).drop_duplicates("event_id", keep="last").set_index("event_id"); g = g.loc[g.index.intersection(test)]
        if len(g) >= 0.95 * len(test): G[t] = g
        else: print("incomplete", t, len(g))
    res = {"_tags": list(G), "_n_test": len(test)}
    for t, g in G.items():
        comp = comp_all.reindex(g.index).to_numpy(); T = ref.reindex(g.index); r = {"n": int(len(g))}
        for grp in GROUPS:
            c = counts(g, T, grp); r[grp] = {nm: boot(c, comp, lambda x, i=i: prf(x)[i], 2000, rng) for i, nm in enumerate(("P", "R", "F1"))}
        res[t] = r
    for x, y in PAIRS:
        if x in G and y in G:
            ix = G[x].index.intersection(G[y].index); comp = comp_all.reindex(ix).to_numpy(); T = ref.reindex(ix); r = {"n": int(len(ix))}
            for grp in GROUPS:
                ca, cb = counts(G[x].loc[ix], T, grp), counts(G[y].loc[ix], T, grp); cols = {**{"a" + k: v for k, v in ca.items()}, **{"b" + k: v for k, v in cb.items()}}
                r[grp] = {"F1": boot(cols, comp, lambda c: prf({k: c["a" + k] for k in ("tp", "fp", "fn")})[2] - prf({k: c["b" + k] for k in ("tp", "fp", "fn")})[2], 2000, rng)}
            res[f"{x}__minus__{y}"] = r
            print(f"{x.replace('_rot0_eval', ''):24s} - {y.replace('_rot0_eval', ''):10s} " + " | ".join(f"{grp} {r[grp]['F1'][0]:+.3f} [{r[grp]['F1'][1]:+.3f}, {r[grp]['F1'][2]:+.3f}]" for grp in ("all", "face", "hands")))
    out = R / "results/vl2/ginterv_regions_rot0.json"; out.write_text(json.dumps(res, indent=1)); print("written", out); return 0

if __name__ == "__main__":
    raise SystemExit(main())
