#!/usr/bin/env python3
"""Two analyses on the fixed test set (782 events) from files that already exist; no model is run.
 (a) frozen models on the test events: state 2AFC (letter readout, same candidates) of the frozen-model study, per input condition, restricted
     to the test events (results/omni/e1_test, results/ming/e1_test; t2 rows), with paired differences between conditions.
 (b) subsets by what the frozen TEXT READER could do with the reference texts (results/baselines_cheap/llm_3pis_shard*.csv):
       ti  text-insufficient : reader accuracy with the transcript <= 0.5
       ts  text-sufficient   : reader accuracy with the transcript >  0.5
       vd  vision-dependent  : ti AND reader accuracy with observer behaviour + transcript > 0.5
     The subsets are defined from the reference texts and a model that is not among the compared ones; they are EXPLORATORY (defined after
     the main results were seen). Reported: state 2AFC of every tuned model and frozen condition per subset, paired differences, and the
     interaction (difference on ti minus difference on ts) with a cluster bootstrap over components.
 Output: results/vl2/extras_rot0.json        test_extras.py [--tags a,b,...]"""
from __future__ import annotations
import argparse, glob, json
import numpy as np, pandas as pd
from analysis_common import R

TAGS = ("g31base_rot0_eval,g31baseblank_rot0_eval,g31blank_rot0_eval,g31body_rot0_eval,g31blank_s43_rot0_eval,g31blank_s44_rot0_eval,g31body_s43_rot0_eval,g31body_s44_rot0_eval,r0_rot0_eval,r1blank_rot0_eval,r1blank_s43_rot0_eval,r1blank_s44_rot0_eval,r1g_rot0_eval,r1g_s43_rot0_eval,r1g_s44_rot0_eval,r2g_rot0_eval,r3g_rot0_eval,"
        "r3g_s43_rot0_eval,r3g_s44_rot0_eval,r4g_rot0_eval,r5g_rot0_eval,r6g_rot0_eval,r1oh_rot0_eval,rface_rot0_eval,r3e_projT_rot0_eval,r1paper_rot0_eval,r3g_faceswap_rot0_eval,r3g_faceblank_rot0_eval,"
        "r1g_bodyblank_rot0_eval,r1g_bodyswap_rot0_eval,r3g_bodyblank_rot0_eval,r3g_bodyswap_rot0_eval,r1blank_f25_rot0_eval,r1blank_f50_rot0_eval,r1g_f25_rot0_eval,r1g_f50_rot0_eval,r2g_s43_rot0_eval,r2g_s44_rot0_eval")
PAIRS = [("g31body_rot0_eval", "g31blank_rot0_eval"), ("g31body_rot0_eval", "g31base_rot0_eval"), ("g31blank_rot0_eval", "g31base_rot0_eval"), ("g31base_rot0_eval", "g31baseblank_rot0_eval"), ("g31body_rot0_eval", "r1g_rot0_eval"), ("g31blank_rot0_eval", "r1blank_rot0_eval"), ("g31base_rot0_eval", "r1g_rot0_eval"), ("g31base_rot0_eval", "r1blank_rot0_eval"), ("r1g_rot0_eval", "r1blank_rot0_eval"), ("r3g_rot0_eval", "r1blank_rot0_eval"), ("rface_rot0_eval", "r1blank_rot0_eval"), ("r2g_rot0_eval", "r1blank_rot0_eval"),
         ("r4g_rot0_eval", "r1blank_rot0_eval"), ("r3g_rot0_eval", "r1g_rot0_eval"), ("r1blank_rot0_eval", "r0_rot0_eval"),
         ("r3g_faceswap_rot0_eval", "r3g_rot0_eval"), ("r3g_faceblank_rot0_eval", "r3g_rot0_eval"), ("r3g_faceswap_rot0_eval", "r1g_rot0_eval"), ("r3g_faceblank_rot0_eval", "r1g_rot0_eval"),
         ("r1g_bodyblank_rot0_eval", "r1g_rot0_eval"), ("r1g_bodyswap_rot0_eval", "r1g_rot0_eval"), ("r1g_bodyblank_rot0_eval", "r1blank_rot0_eval"), ("r3g_bodyblank_rot0_eval", "r3g_rot0_eval"),
         ("r3g_bodyswap_rot0_eval", "r3g_rot0_eval"), ("r1g_f25_rot0_eval", "r1blank_f25_rot0_eval"), ("r1g_f50_rot0_eval", "r1blank_f50_rot0_eval"), ("r2g_rot0_eval", "r1g_rot0_eval")]
FROZEN = {"omni": "results/omni/e1_test/t2_shard*.csv", "ming": "results/ming/e1_test/t2_shard*.csv"}
# the contrast family of the frozen-model study (analysis of results/omni/e1_test): visual gain C3-C2, partner gain C3-C4, acoustic gain C2-C1,
# shuffled-video check C4-SHUF, perception gap ORACLE-C3, muted video against the prior V-C0; plus transcript C1-C0 and target clip with sound C4-C1
FPAIRS = [("C3", "C2"), ("C3", "C4"), ("C2", "C1"), ("C4", "SHUF"), ("ORACLE", "C3"), ("V", "C0"), ("C1", "C0"), ("C4", "C1")]

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", default=TAGS); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out", default="extras_rot0.json"); a = ap.parse_args()
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id)
    comp = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id.reindex(test); rng = np.random.default_rng(0)
    comps = np.unique(comp.to_numpy()); cidx = {c: np.where(comp.to_numpy() == c)[0] for c in comps}
    draws = [np.concatenate([cidx[c] for c in rng.choice(comps, len(comps))]) for _ in range(a.boot)]   # the same resamples for every statistic
    def ci(x: np.ndarray, mask: np.ndarray | None = None) -> list:
        """mean of x over events (optionally inside a subset) with a 95% cluster-bootstrap interval; NaN events are left out"""
        x = np.where(mask, x, np.nan) if mask is not None else x
        if np.isfinite(x).sum() == 0: return [None, None, None, 0]
        v = [np.nanmean(x[d]) for d in draws if np.isfinite(x[d]).any()]
        return [float(np.nanmean(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(np.isfinite(x).sum())]
    def inter(x: np.ndarray, m1: np.ndarray, m2: np.ndarray) -> list:
        f = lambda d: np.nanmean(np.where(m1, x, np.nan)[d]) - np.nanmean(np.where(m2, x, np.nan)[d]); idx = np.arange(len(x))
        v = [f(d) for d in draws]; return [float(f(idx)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    # reference reader -> subsets
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "results/baselines_cheap/llm_3pis_shard*.csv")))]).drop_duplicates(["event_id", "d_rank", "row", "order"])
    base = b.groupby(["event_id", "row"]).a.mean().unstack().reindex(test)
    ti = (base["transcript"] <= 0.5).to_numpy(); ts = (base["transcript"] > 0.5).to_numpy(); vd = ti & (base["behaviour+transcript"] > 0.5).to_numpy()
    cond = sp.set_index("event_id").condition.reindex(test).to_numpy()   # improvised and naturalistic recordings are reported separately (condition is confounded with site)
    subs = {"all": np.ones(len(test), bool), "ti": ti, "ts": ts, "vd": vd, "imp": cond == "improvised", "nat": cond == "naturalistic"}
    out = {"_n": {k: int(v.sum()) for k, v in subs.items()}, "_components": {k: int(comp[v].nunique()) for k, v in subs.items()},
           "_reader": {k: {s: ci(base[k].to_numpy(float), m) for s, m in subs.items()} for k in ("prior", "transcript", "behaviour", "behaviour+transcript")}}
    print("subsets:", out["_n"], "components:", out["_components"])
    # tuned models
    ev = {}
    for t in a.tags.split(","):
        for kind in ("letter", "lik"):
            f = R / "results/vl2" / t / f"{kind}.csv"
            if not f.exists() or f.stat().st_size < 50: continue
            g = pd.read_csv(f); g = g.drop_duplicates(["event_id", "d_rank"] + (["order"] if "order" in g else []), keep="last")
            if g.event_id.nunique() < 0.95 * len(test): continue
            ev[(t, kind)] = g.groupby("event_id").a.mean().reindex(test).to_numpy(float)
    for (t, kind), x in ev.items():
        out.setdefault(t, {})[kind] = {s: ci(x, m) for s, m in subs.items()}
    for x, y in PAIRS:
        for kind in ("letter", "lik"):
            if (x, kind) in ev and (y, kind) in ev:
                d = ev[(x, kind)] - ev[(y, kind)]
                out.setdefault(f"{x}__minus__{y}", {})[kind] = {**{s: ci(d, m) for s, m in subs.items()}, "ti_minus_ts": inter(d, ti, ts), "vd_minus_ts": inter(d, vd, ts)}
    # seed replicates: per-event mean over the seeds of a model family; spread of the test-set mean over seeds; paired differences between
    # families on the seeds that both have (same split, training seeds 42 / 43 / 44)
    FAM = {"gblank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "gbody": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"], "blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"],
           "face": ["r3g_rot0_eval", "r3g_s43_rot0_eval", "r3g_s44_rot0_eval"], "fixed": ["r2g_rot0_eval", "r2g_s43_rot0_eval", "r2g_s44_rot0_eval"]}
    sa = {}
    for kind in ("letter", "lik"):
        have = {f: [i for i, t in enumerate(ts_) if (t, kind) in ev] for f, ts_ in FAM.items()}
        for f, ii in have.items():
            if not ii: continue
            xs = [ev[(FAM[f][i], kind)] for i in ii]; m = [float(np.nanmean(x)) for x in xs]
            sa.setdefault(f, {})[kind] = {"n_seeds": len(ii), "mean": float(np.mean(m)), "sd": float(np.std(m, ddof=1)) if len(m) > 1 else None, "min": min(m), "max": max(m),
                                          **{s: ci(np.mean(xs, 0), msk) for s, msk in subs.items()}}
        for fa, fb in (("gbody", "gblank"), ("body", "blank"), ("face", "body"), ("face", "blank"), ("fixed", "body"), ("fixed", "face")):
            ii = sorted(set(have[fa]) & set(have[fb]))
            if not ii: continue
            d = np.mean([ev[(FAM[fa][i], kind)] for i in ii], 0) - np.mean([ev[(FAM[fb][i], kind)] for i in ii], 0)
            sa.setdefault(f"{fa}__minus__{fb}", {})[kind] = {"n_seeds": len(ii), **{s: ci(d, msk) for s, msk in subs.items()}, "ti_minus_ts": inter(d, ti, ts), "vd_minus_ts": inter(d, vd, ts)}
    # the same comparison for the description measures (TEM, event F per moment, judge average: means per moment; cue F1: micro F1 per seed, averaged)
    from score_vl2 import per_event, prf
    data_ = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); ref_ = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id"); PE = {}
    for ts_ in FAM.values():
        for t_ in ts_:
            if (R / "results/vl2" / t_ / "judge.parquet").exists() and (R / "results/vl2" / t_ / "gen_cues.parquet").exists(): PE[t_] = per_event(t_, data_, ref_).reindex(test)
    allix = np.arange(len(test))
    def bci(stat) -> list:
        v = [stat(d) for d in draws]; return [float(stat(allix)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    def f1m(tags_, d): return float(np.mean([prf({k: PE[t_]["llm_" + k].to_numpy(float)[d] for k in ("tp", "fp", "fn")})[2] for t_ in tags_]))
    for fa, fb in (("gbody", "gblank"), ("body", "blank"), ("face", "body"), ("face", "blank"), ("fixed", "body"), ("fixed", "face")):
        ii = [i for i in range(3) if FAM[fa][i] in PE and FAM[fb][i] in PE]
        if not ii: continue
        ta, tb = [FAM[fa][i] for i in ii], [FAM[fb][i] for i in ii]; r_ = {"n_seeds": len(ii)}
        for m_ in ("tem", "ev_F_per_event", "vc_avg"):
            dd = np.nanmean([PE[t_][m_].to_numpy(float) for t_ in ta], 0) - np.nanmean([PE[t_][m_].to_numpy(float) for t_ in tb], 0); r_[m_] = bci(lambda d, dd=dd: np.nanmean(dd[d]))
        r_["cue_F1_llm"] = bci(lambda d: f1m(ta, d) - f1m(tb, d))
        for cn in ("imp", "nat"):   # the same differences inside each condition
            mk = subs[cn]
            for m_ in ("tem", "ev_F_per_event"):
                dd = np.nanmean([PE[t_][m_].to_numpy(float) for t_ in ta], 0) - np.nanmean([PE[t_][m_].to_numpy(float) for t_ in tb], 0); r_[f"{m_}_{cn}"] = bci(lambda d, dd=dd, mk=mk: np.nanmean(dd[d][mk[d]]))
            r_[f"cue_F1_llm_{cn}"] = bci(lambda d, mk=mk: f1m(ta, d[mk[d]]) - f1m(tb, d[mk[d]]))
        sa.setdefault(f"{fa}__minus__{fb}", {})["desc"] = r_
        print(f"seed average {fa} - {fb}: TEM {r_['tem'][0]:+.3f} [{r_['tem'][1]:+.3f}, {r_['tem'][2]:+.3f}] | cue F1 {r_['cue_F1_llm'][0]:+.3f} [{r_['cue_F1_llm'][1]:+.3f}, {r_['cue_F1_llm'][2]:+.3f}] over {len(ii)} seeds")
    out["_seedavg"] = sa
    for k, r in sa.items():
        if "letter" in r: print(f"seed average {k:20s} letter {r['letter']['all'][0]:+.3f} [{r['letter']['all'][1]:+.3f}, {r['letter']['all'][2]:+.3f}] over {r['letter']['n_seeds']} seeds")
    for t in [k for k in out if not k.startswith("_")]:
        r = out[t].get("letter")
        if r: print(f"{t:52s} letter all {r['all'][0]:+.3f} | ti {r['ti'][0]:+.3f} | ts {r['ts'][0]:+.3f} | vd {r['vd'][0]:+.3f}" + (f" | ti-ts {'%+.3f [%+.3f, %+.3f]' % tuple(r['ti_minus_ts'])}" if "ti_minus_ts" in r else ""))
    # frozen models
    for name, pat in FROZEN.items():
        fs = sorted(glob.glob(str(R / pat)))
        if not fs: continue
        g = pd.concat([pd.read_csv(f, usecols=["event_id", "condition", "d_rank", "order", "a"]) for f in fs]).dropna(subset=["a"]).drop_duplicates(["event_id", "condition", "d_rank", "order"], keep="last")
        pe = g[g.event_id.isin(set(test))].groupby(["event_id", "condition"]).a.mean().unstack().reindex(test); res = {}
        for c in pe.columns: res[c] = {s: ci(pe[c].to_numpy(float), m) for s, m in subs.items()}
        for x, y in FPAIRS:
            if x in pe and y in pe:
                d = (pe[x] - pe[y]).to_numpy(float); res[f"{x}__minus__{y}"] = {**{s: ci(d, m) for s, m in subs.items()}, "ti_minus_ts": inter(d, ti, ts), "vd_minus_ts": inter(d, vd, ts)}
        out[f"_frozen_{name}"] = res
        print(f"frozen {name}:", {c: (round(res[c]['all'][0], 3), res[c]['all'][3]) for c in pe.columns})
        for k, r in res.items():
            if "__minus__" in k: print(f"   {k:22s} all {'%+.3f [%+.3f, %+.3f] n=%d' % tuple(r['all'])} | ti {r['ti'][0]:+.3f} | ts {r['ts'][0]:+.3f} | ti-ts {'%+.3f [%+.3f, %+.3f]' % tuple(r['ti_minus_ts'])}")
    (R / "results/vl2" / a.out).write_text(json.dumps(out, indent=1)); print("written", R / "results/vl2" / a.out); return 0

if __name__ == "__main__":
    raise SystemExit(main())
