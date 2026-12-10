#!/usr/bin/env python3
"""Two re-analyses of saved outputs that the review of 4 Dec 2026 asked for (no model is run):
 donor   same-person replacement: the descriptions written with the model's own frames and with the frames of the donor moment are both scored against the
         observer's note of the ORIGINAL moment and against the note of the DONOR moment (cue F1 in the same cue space, same parser outputs). A loss against the
         original with a gain against the donor means that the description followed the donor's behaviour; a loss alone means sensitivity to the right clip.
 tuning  does tuning change how much the frames add? (tuned body - tuned blank) - (untuned body - untuned blank) in cue F1, paired by moment.
Cluster bootstrap over components as everywhere (score_vl2.boot, 2000 draws). Output: results/vl2/review2_rot0.json"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from analysis_common import R
from score_vl2 import boot, prf
from cue_extras import counts, keys

def main() -> int:
    data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    ref = pd.read_parquet(R / "manifests/cues_3pv.parquet").drop_duplicates("event_id", keep="last").set_index("event_id"); rng = np.random.default_rng(0); out = {}
    G = lambda t: pd.read_parquet(R / "results/vl2" / t / "gen_cues.parquet").drop_duplicates("event_id", keep="last").set_index("event_id")
    kc = [f"llm_{k}" for k in keys("all")]; f1 = lambda c, p: prf({k: c[p + k] for k in ("tp", "fp", "fn")})[2]
    for name, own, swp in (("vl2", "r1g_rot0_eval", "r1g_bodyperson_rot0_eval"), ("gemma", "g31body_rot0_eval", "g31body_bodyperson_rot0_eval")):
        mp = pd.read_csv(R / "results/vl2" / swp / "replacement_map.csv").fillna("").set_index("event_id").person_partner; go, gs = G(own), G(swp)
        ev = [e for e in test if mp.get(e, "") and e in go.index and e in gs.index and mp[e] in ref.index]; don = [mp[e] for e in ev]
        To = ref.reindex(ev); Td = ref.reindex(don); Td.index = ev
        distinct = (To[kc].fillna(False).to_numpy(bool) != Td[kc].fillna(False).to_numpy(bool)).any(1); inter = lambda e: "_".join(e.split("_")[:3]); same_inter = np.array([inter(e) == inter(d) for e, d in zip(ev, don)])
        res = {"n_test": len(test), "n_pairs": len(ev), "share_same_interaction": float(same_inter.mean()), "n_distinct_reference_cues": int(distinct.sum())}
        for label, sel in (("all_pairs", np.ones(len(ev), bool)), ("distinct_pairs", distinct)):
            e_ = [e for e, s in zip(ev, sel) if s]; comp = data.component_id.reindex(e_).to_numpy(); cols = {}
            for p, gen, T in (("so", gs, To), ("sd", gs, Td), ("oo", go, To), ("od", go, Td)):
                c = counts(gen.loc[e_], T.loc[e_], "all"); cols.update({p + k: v for k, v in c.items()})
            r = {"n": len(e_)}
            for p, nm in (("oo", "own_frames_vs_original_note"), ("so", "donor_frames_vs_original_note"), ("od", "own_frames_vs_donor_note"), ("sd", "donor_frames_vs_donor_note")): r[nm] = boot(cols, comp, lambda c, p=p: f1(c, p), 2000, rng)
            r["change_vs_original_note"] = boot(cols, comp, lambda c: f1(c, "so") - f1(c, "oo"), 2000, rng); r["change_vs_donor_note"] = boot(cols, comp, lambda c: f1(c, "sd") - f1(c, "od"), 2000, rng); res[label] = r
        out["donor_" + name] = res
        print(name, {k: v for k, v in res.items() if not isinstance(v, dict)}); [print("  ", lab, {k: (round(v[0], 3), round(v[1], 3), round(v[2], 3)) if isinstance(v, tuple) or isinstance(v, list) else v for k, v in res[lab].items()}) for lab in ("all_pairs", "distinct_pairs")]
    for name, tb, tk, ub, uk in (("vl2", "r1g_rot0_eval", "r1blank_rot0_eval", "r0_rot0_eval", "r0blank_rot0_eval"), ("gemma", "g31body_rot0_eval", "g31blank_rot0_eval", "g31base_rot0_eval", "g31baseblank_rot0_eval")):
        g = {k: G(t) for k, t in (("tb", tb), ("tk", tk), ("ub", ub), ("uk", uk))}; ev = [e for e in test if all(e in x.index for x in g.values())]; comp = data.component_id.reindex(ev).to_numpy(); T = ref.reindex(ev); cols = {}
        for p, x in g.items(): cols.update({p + k: v for k, v in counts(x.loc[ev], T, "all").items()})
        r = {"n": len(ev), "tuned_body_minus_blank": boot(cols, comp, lambda c: f1(c, "tb") - f1(c, "tk"), 2000, rng), "untuned_body_minus_blank": boot(cols, comp, lambda c: f1(c, "ub") - f1(c, "uk"), 2000, rng),
             "difference_of_the_two": boot(cols, comp, lambda c: (f1(c, "tb") - f1(c, "tk")) - (f1(c, "ub") - f1(c, "uk")), 2000, rng)}
        out["tuning_" + name] = r; print("tuning", name, {k: (round(v[0], 3), round(v[1], 3), round(v[2], 3)) if not isinstance(v, int) else v for k, v in r.items()})
    (R / "results/vl2/review2_rot0.json").write_text(json.dumps(out, indent=1)); print("written"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
