#!/usr/bin/env python3
"""Replacements of the body frames at test time on the three training seeds of the tuned VideoLLaMA2 body-frame model (seeds 43 and 44 run on 4 Dec 2026;
the first seed is the run of the paper). Cue F1 over all cues, face cues and hand cues, and the letter readout, with the functions of cue_extras.py and
score_vl2.py. For a model with three seeds, every bootstrap draw computes the measure of each seed on the drawn moments and averages over the seeds
(cluster bootstrap over components, 2,000 draws), as for the main table. Differences are paired by moment: each replacement minus the model with its
own frames, blank frames and same person minus the blank-frame control, own frames minus the control. Conditions for which a seed is missing are
reported and left out. Written to results/vl2/interv_seeds_rot0.json.     python interv_seeds_score.py"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from analysis_common import R
from score_vl2 import boot, prf
from cue_extras import counts

SEEDS = ("", "_s43", "_s44"); KINDS = ("blank", "swap", "person", "static", "shuffle"); GROUPS = ("all", "face", "hands")
COND = {"own": [f"r1g{s}_rot0_eval" for s in SEEDS], "ctl": [f"r1blank{s}_rot0_eval" for s in SEEDS], **{k: [f"r1g{s}_body{k}_rot0_eval" for s in SEEDS] for k in KINDS}}
PAIRS = [(k, "own") for k in KINDS] + [("blank", "ctl"), ("person", "ctl"), ("own", "ctl")]

def main() -> int:
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    comp_all = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id; rng = np.random.default_rng(0)
    ref = pd.read_parquet(R / "manifests/cues_3pv.parquet").drop_duplicates("event_id", keep="last").set_index("event_id"); G, LT = {}, {}
    for c, tags in COND.items():
        for t in tags:
            d = R / "results/vl2" / t
            if (d / "gen_cues.parquet").exists():
                g = pd.read_parquet(d / "gen_cues.parquet").drop_duplicates("event_id", keep="last").set_index("event_id"); g = g.loc[g.index.intersection(test)]
                if len(g) >= 0.95 * len(test): G[t] = g
            if (d / "letter.csv").exists():
                l = pd.read_csv(d / "letter.csv").drop_duplicates(["event_id", "d_rank", "order"]); l = l[l.event_id.isin(test)].groupby(["event_id", "d_rank"]).a.mean().groupby("event_id").mean()
                if len(l) >= 0.95 * len(test): LT[t] = l
    okc = [c for c, tags in COND.items() if all(t in G for t in tags)]; okl = [c for c, tags in COND.items() if all(t in LT for t in tags)]
    print("cue runs complete for:", okc, "| letter complete for:", okl, "| missing cue runs:", [t for tags in COND.values() for t in tags if t not in G])
    res = {"_n_test": len(test), "_seeds": ["42", "43", "44"], "_complete_cue": okc, "_complete_letter": okl}
    f1 = lambda c, s: prf({k: c[f"{s}{k}"] for k in ("tp", "fp", "fn")})[2]
    def cols(tags, ix, grp, pre):
        T = ref.reindex(ix); out = {}
        for j, t in enumerate(tags):
            for k, v in counts(G[t].loc[ix], T, grp).items(): out[f"{pre}{j}{k}"] = v
        return out
    for c in okc:                                                       # levels: per seed and the average over seeds
        ix = sorted(set.intersection(*[set(G[t].index) for t in COND[c]])); comp = comp_all.reindex(ix).to_numpy(); r = {"n": len(ix)}
        for grp in GROUPS:
            cc = cols(COND[c], ix, grp, "a"); r[grp] = {"seeds": [float(f1(cc, f"a{j}")) for j in range(3)], "mean": boot(cc, comp, lambda x: float(np.mean([f1(x, f"a{j}") for j in range(3)])), 2000, rng)}
        if c in okl:
            il = sorted(set.intersection(*[set(LT[t].index) for t in COND[c]])); cl = comp_all.reindex(il).to_numpy(); L = {f"s{j}": LT[t].reindex(il).to_numpy(float) for j, t in enumerate(COND[c])}
            r["letter"] = {"seeds": [float(np.nanmean(L[f"s{j}"])) for j in range(3)], "mean": boot(L, cl, lambda x: float(np.mean([np.nanmean(x[f"s{j}"]) for j in range(3)])), 2000, rng)}
        res[c] = r; print(f"{c:8s} " + " | ".join(f"{g} {r[g]['mean'][0]:.3f} ({min(r[g]['seeds']):.3f}-{max(r[g]['seeds']):.3f})" for g in list(GROUPS) + (["letter"] if "letter" in r else [])))
    for x, y in PAIRS:                                                  # paired differences of the seed averages
        if x not in okc or y not in okc: print("skipped", x, "-", y); continue
        ix = sorted(set.intersection(*[set(G[t].index) for t in COND[x] + COND[y]])); comp = comp_all.reindex(ix).to_numpy(); r = {"n": len(ix)}
        for grp in GROUPS:
            cc = {**cols(COND[x], ix, grp, "a"), **cols(COND[y], ix, grp, "b")}
            r[grp] = boot(cc, comp, lambda v: float(np.mean([f1(v, f"a{j}") for j in range(3)]) - np.mean([f1(v, f"b{j}") for j in range(3)])), 2000, rng)
            r[grp + "_seeds"] = [float(f1(cc, f"a{j}") - f1(cc, f"b{j}")) for j in range(3)]
        if x in okl and y in okl:
            il = sorted(set.intersection(*[set(LT[t].index) for t in COND[x] + COND[y]])); cl = comp_all.reindex(il).to_numpy()
            d = np.mean([LT[t].reindex(il).to_numpy(float) for t in COND[x]], 0) - np.mean([LT[t].reindex(il).to_numpy(float) for t in COND[y]], 0)
            r["letter"] = boot({"x": d}, cl, lambda v: float(np.nanmean(v["x"])), 2000, rng)
        res[f"{x}__minus__{y}"] = r
        print(f"{x:8s} - {y:4s} " + " | ".join(f"{g} {r[g][0]:+.3f} [{r[g][1]:+.3f}, {r[g][2]:+.3f}]" for g in list(GROUPS) + (["letter"] if "letter" in r else [])) + "  | per seed, all cues: " + ", ".join(f"{v:+.3f}" for v in r["all_seeds"]))
    out = R / "results/vl2/interv_seeds_rot0.json"; out.write_text(json.dumps(res, indent=1)); print("written", out); return 0

if __name__ == "__main__":
    raise SystemExit(main())
