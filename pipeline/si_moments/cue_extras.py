#!/usr/bin/env python3
"""Two analyses of the cues in the generated behaviour lines on the fixed test set, from files that already exist; no model is run.
 (a) by body region: precision, recall and F1 of the generated cues against the observer's cues, separately for the cues of the
     face (brows, eyes, mouth), the head, the hands and the posture (regions of cue_ontology.py), with paired differences between models.
     Which cues do the frames add, and which does a face stream add?
 (b) second parser: the same cue F1 when generated and reference texts are both read by another parser model
     (results/vl2/<tag>/gen_cues_<suffix>.parquet from parse_gen_cues.py --model ... --suffix ..., manifests/cues_3pv_<suffix>.parquet).
Cluster bootstrap over dyad components; differences on the events both models answered.
 Output: results/vl2/cue_extras_rot0.json        cue_extras.py [--tags a,b,...] [--suffix granite]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from analysis_common import R
from cue_ontology import ONTOLOGY
from score_vl2 import boot, prf

TAGS = ("g31base_rot0_eval,g31baseblank_rot0_eval,g31blank_rot0_eval,g31body_rot0_eval,g31blank_s43_rot0_eval,g31blank_s44_rot0_eval,g31body_s43_rot0_eval,g31body_s44_rot0_eval,r0_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r2g_rot0_eval,r3g_rot0_eval,r4g_rot0_eval,r5g_rot0_eval,r6g_rot0_eval,r6g_ep2_rot0_eval,r1oh_rot0_eval,r1oh_txtswap_rot0_eval,rface_rot0_eval,r1blank_s43_rot0_eval,r1blank_s44_rot0_eval,r1g_s43_rot0_eval,"
        "r1g_s44_rot0_eval,r2g_s43_rot0_eval,r2g_s44_rot0_eval,r1blank_f25_rot0_eval,r1blank_f50_rot0_eval,r1g_f25_rot0_eval,r1g_f50_rot0_eval,r3g_s43_rot0_eval,r3g_s44_rot0_eval,r3g_faceswap_rot0_eval,r3g_faceblank_rot0_eval,r3g_bodyswap_rot0_eval,r3g_bodyblank_rot0_eval,r1g_bodyswap_rot0_eval,"
        "r1g_bodyblank_rot0_eval,r1g_bodyperson_rot0_eval,r1g_bodystatic_rot0_eval,r1g_bodyshuffle_rot0_eval,r3g_faceperson_rot0_eval,r3g_facestatic_rot0_eval,bench_omni_eval,bench_vl_eval,bench_vl32_eval,bench_vl3_eval,bench_ming_eval,bench_nemo_eval,bench_gemma_eval")
PAIRS = [("g31body_rot0_eval", "g31blank_rot0_eval"), ("g31body_rot0_eval", "g31base_rot0_eval"), ("g31blank_rot0_eval", "g31base_rot0_eval"), ("g31base_rot0_eval", "g31baseblank_rot0_eval"), ("g31body_rot0_eval", "r1g_rot0_eval"), ("g31blank_rot0_eval", "r1blank_rot0_eval"), ("g31base_rot0_eval", "r1g_rot0_eval"), ("g31base_rot0_eval", "r1blank_rot0_eval"), ("g31base_rot0_eval", "bench_gemma_eval"), ("r1g_rot0_eval", "r1blank_rot0_eval"), ("r3g_rot0_eval", "r1g_rot0_eval"), ("rface_rot0_eval", "r1g_rot0_eval"), ("r2g_rot0_eval", "r1g_rot0_eval"), ("r1blank_rot0_eval", "r0_rot0_eval"),
         ("r3g_faceswap_rot0_eval", "r3g_rot0_eval"), ("r3g_faceblank_rot0_eval", "r3g_rot0_eval"), ("r3g_bodyswap_rot0_eval", "r3g_rot0_eval"), ("r3g_bodyblank_rot0_eval", "r3g_rot0_eval"),
         ("r1g_bodyswap_rot0_eval", "r1g_rot0_eval"), ("r1g_bodyblank_rot0_eval", "r1g_rot0_eval"), ("r1g_bodyblank_rot0_eval", "r1blank_rot0_eval"),
         ("r1g_bodyperson_rot0_eval", "r1g_rot0_eval"), ("r1g_bodystatic_rot0_eval", "r1g_rot0_eval"), ("r1g_bodyshuffle_rot0_eval", "r1g_rot0_eval"), ("r3g_faceperson_rot0_eval", "r3g_rot0_eval"),
         ("r3g_facestatic_rot0_eval", "r3g_rot0_eval"), ("r5g_rot0_eval", "r1g_rot0_eval"), ("r3g_rot0_eval", "r5g_rot0_eval"), ("r4g_rot0_eval", "r1g_rot0_eval"),
         ("r6g_rot0_eval", "r1g_rot0_eval"), ("r6g_rot0_eval", "r4g_rot0_eval"), ("r6g_rot0_eval", "r5g_rot0_eval"), ("r3g_rot0_eval", "r6g_rot0_eval"), ("r6g_ep2_rot0_eval", "r1g_rot0_eval"), ("r1oh_rot0_eval", "r1g_rot0_eval"), ("r1oh_rot0_eval", "r6g_rot0_eval"), ("r1oh_txtswap_rot0_eval", "r1oh_rot0_eval")]
FAM = {"gblank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "gbody": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"], "blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"],
       "fixed": ["r2g_rot0_eval", "r2g_s43_rot0_eval", "r2g_s44_rot0_eval"], "face": ["r3g_rot0_eval", "r3g_s43_rot0_eval", "r3g_s44_rot0_eval"]}
GROUPS = {"face": ["brows", "eyes", "mouth"], "head": ["head"], "hands": ["hands"], "posture": ["posture"], "all": list(ONTOLOGY)}

def keys(g: str) -> list[str]: return [f"{r}_{a}" for r in GROUPS[g] for a in ONTOLOGY[r]]

def counts(H: pd.DataFrame, T: pd.DataFrame, g: str, pre: str = "llm") -> dict:
    h = H[[f"{pre}_{k}" for k in keys(g)]].fillna(False).to_numpy(bool); t = T[[f"{pre}_{k}" for k in keys(g)]].fillna(False).to_numpy(bool)
    return {"tp": (h & t).sum(1).astype(float), "fp": (h & ~t).sum(1).astype(float), "fn": (~h & t).sum(1).astype(float)}

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", default=TAGS); ap.add_argument("--suffix", default="granite"); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    comp_all = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id; rng = np.random.default_rng(0)
    out = {"_n_test": len(test)}
    for name, gen_file, ref_file in (("region", "gen_cues.parquet", "cues_3pv.parquet"), (f"parser_{a.suffix}", f"gen_cues_{a.suffix}.parquet", f"cues_3pv_{a.suffix}.parquet")):
        if not (R / "manifests" / ref_file).exists(): continue
        ref = pd.read_parquet(R / "manifests" / ref_file).drop_duplicates("event_id", keep="last").set_index("event_id"); G = {}
        for t in a.tags.split(","):
            f = R / "results/vl2" / t / gen_file
            if not f.exists(): continue
            g = pd.read_parquet(f).drop_duplicates("event_id", keep="last").set_index("event_id"); g = g.loc[g.index.intersection(test)]
            if len(g) >= 0.95 * len(test): G[t] = g
        groups = list(GROUPS) if name == "region" else ["all"]; res = {"_tags": list(G), "_ref_cited": {g: float(ref.reindex(test)[[f"llm_{k}" for k in keys(g)]].fillna(False).to_numpy(bool).sum(1).mean()) for g in groups}}
        for t, g in G.items():
            comp = comp_all.reindex(g.index).to_numpy(); T = ref.reindex(g.index); r = {"n": int(len(g))}
            for grp in groups:
                c = counts(g, T, grp); r[grp] = {nm: boot(c, comp, lambda x, i=i: prf(x)[i], a.boot, rng) for i, nm in enumerate(("P", "R", "F1"))}
                r[grp]["n_gen"] = float((c["tp"] + c["fp"]).mean())
            res[t] = r
        for x, y in PAIRS:
            if x in G and y in G:
                ix = G[x].index.intersection(G[y].index); comp = comp_all.reindex(ix).to_numpy(); T = ref.reindex(ix); r = {"n": int(len(ix))}
                for grp in groups:
                    ca, cb = counts(G[x].loc[ix], T, grp), counts(G[y].loc[ix], T, grp); cols = {**{"a" + k: v for k, v in ca.items()}, **{"b" + k: v for k, v in cb.items()}}
                    r[grp] = {nm: boot(cols, comp, lambda c, i=i: prf({k: c["a" + k] for k in ("tp", "fp", "fn")})[i] - prf({k: c["b" + k] for k in ("tp", "fp", "fn")})[i], a.boot, rng)
                              for i, nm in enumerate(("P", "R", "F1"))}
                res[f"{x}__minus__{y}"] = r
        if name == "region":   # seed replicates: F1 per region as the mean over the seeds of a family; paired differences of these means
            fam = {}
            for f_, ts_ in FAM.items():
                have = [t_ for t_ in ts_ if t_ in G]
                if have: fam[f_] = {grp: {"n_seeds": len(have), "mean": float(np.mean([res[t_][grp]["F1"][0] for t_ in have])), "min": float(min(res[t_][grp]["F1"][0] for t_ in have)), "max": float(max(res[t_][grp]["F1"][0] for t_ in have))} for grp in groups}
            for fa, fb in (("gbody", "gblank"), ("body", "blank"), ("face", "body"), ("fixed", "body"), ("fixed", "face")):
                ii = [i for i in range(3) if FAM[fa][i] in G and FAM[fb][i] in G]
                if not ii: continue
                ta, tb = [FAM[fa][i] for i in ii], [FAM[fb][i] for i in ii]; ix = sorted(set.intersection(*[set(G[t_].index) for t_ in ta + tb])); comp = comp_all.reindex(ix).to_numpy(); T = ref.reindex(ix); r = {"n_seeds": len(ii)}
                for grp in groups:
                    cols = {f"{s}{j}{k}": v for s, tg in (("a", ta), ("b", tb)) for j, t_ in enumerate(tg) for k, v in counts(G[t_].loc[ix], T, grp).items()}
                    mf = lambda c, s: float(np.mean([prf({k: c[f"{s}{j}{k}"] for k in ("tp", "fp", "fn")})[2] for j in range(len(ii))]))
                    r[grp] = boot(cols, comp, lambda c: mf(c, "a") - mf(c, "b"), a.boot, rng)
                fam[f"{fa}__minus__{fb}"] = r
                print(f"  seed average {fa} - {fb} ({len(ii)} seeds): " + " | ".join(f"{grp} {r[grp][0]:+.3f} [{r[grp][1]:+.3f}, {r[grp][2]:+.3f}]" for grp in groups))
            res["_families"] = fam
        out[name] = res
        print(f"== {name}: {len(G)} models; reference cues per moment {res['_ref_cited']}")
        for t in G: print(f"  {t:28s} " + " | ".join(f"{grp} F1 {res[t][grp]['F1'][0]:.3f}" for grp in groups))
        for k, r in res.items():
            if "__minus__" in k and not k.startswith("_"): print(f"  {k.replace('_rot0_eval', '').replace('__minus__', ' - '):34s} " + " | ".join(f"{grp} {r[grp]['F1'][0]:+.3f} [{r[grp]['F1'][1]:+.3f}, {r[grp]['F1'][2]:+.3f}]" for grp in groups))
    (R / "results/vl2/cue_extras_rot0.json").write_text(json.dumps(out, indent=1)); print("written", R / "results/vl2/cue_extras_rot0.json"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
