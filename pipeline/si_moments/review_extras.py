#!/usr/bin/env python3
"""Analyses added in revision, all from outputs that exist (CPU; one sentence-embedding model on CPU). Cluster bootstrap over dyad components.
 state_match   DIRECT score of the generated state sentence: is it closer (cosine of mpnet sentence embeddings) to the observer's state note of
               the moment than to each of the three distractor notes? Empty state parts count as a tie (0.5). The two-alternative readouts of
               eval_vl2.py rank candidate texts and do not look at the generated sentence; this measure does.
 interaction   tuning x vision: (tuned body - tuned blank) - (untuned body - untuned blank), paired by moment, letter and likelihood readout.
 pools         letter readout by the source of the distractor (same interaction / another interaction of the person / fallback), tuned models and
               frozen conditions; and on the pairs that the options-only row of the frozen model does not get right (prior-adjusted).
 loco          leave-one-component-out range of the main differences of the seed averages.
 audit         the observers' behaviour notes: share with inferential phrases (parser), with a state word of the paired state note, and the
               'movement-only' subset (neither); frozen-model contrasts on that subset.
 t1_paired     cue perception of the frozen model: paired difference of the AUC with muted video and with the transcript, per cue and condition.
 Output: results/vl2/review_rot0.json       review_extras.py [--boot 2000]"""
from __future__ import annotations
import argparse, glob, json, re
import numpy as np, pandas as pd
from analysis_common import R
from score_vl2 import per_event, prf

FAM = {"gblank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "gbody": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"], "blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"],
       "fixed": ["r2g_rot0_eval", "r2g_s43_rot0_eval", "r2g_s44_rot0_eval"], "face": ["r3g_rot0_eval", "r3g_s43_rot0_eval", "r3g_s44_rot0_eval"]}
SM_TAGS = ["r0_rot0_eval", "base_const_eval", "base_retr_eval", "r1blank_rot0_eval", "r1g_rot0_eval", "r2g_rot0_eval", "r3g_rot0_eval", "r4g_rot0_eval", "r5g_rot0_eval", "r6g_rot0_eval", "r1oh_rot0_eval", "rface_rot0_eval",
           "bench_omni_eval", "bench_vl_eval", "bench_vl32_eval", "bench_vl3_eval", "bench_ming_eval", "bench_nemo_eval", "bench_gemma_eval", "g31base_rot0_eval", "g31baseblank_rot0_eval", "g31blank_rot0_eval", "g31body_rot0_eval"] + [t for v in FAM.values() for t in v[1:]]
SM_PAIRS = [("g31body_rot0_eval", "g31blank_rot0_eval"), ("g31body_rot0_eval", "g31base_rot0_eval"), ("g31blank_rot0_eval", "g31base_rot0_eval"), ("g31base_rot0_eval", "g31baseblank_rot0_eval"), ("g31body_rot0_eval", "r1g_rot0_eval"), ("g31blank_rot0_eval", "r1blank_rot0_eval"), ("g31base_rot0_eval", "r1g_rot0_eval"), ("g31base_rot0_eval", "r1blank_rot0_eval"), ("r1g_rot0_eval", "r1blank_rot0_eval"), ("r3g_rot0_eval", "r1g_rot0_eval"), ("r1blank_rot0_eval", "r0_rot0_eval"), ("r1blank_rot0_eval", "base_retr_eval"), ("r1g_rot0_eval", "base_retr_eval"),
            ("base_retr_eval", "base_const_eval"), ("r1g_rot0_eval", "bench_vl32_eval"), ("r5g_rot0_eval", "r1g_rot0_eval"), ("r3g_rot0_eval", "r5g_rot0_eval"), ("r6g_rot0_eval", "r1g_rot0_eval"), ("r6g_rot0_eval", "r4g_rot0_eval"), ("r3g_rot0_eval", "r6g_rot0_eval"), ("r1oh_rot0_eval", "r1g_rot0_eval")]
STOP = set("the a an and or of to in is was were are be been being their his her its they he she it with at on for from as that this then while very quite also but not no participant person target "
           "seemed seems appeared appears felt feeling feel looked look looks slightly bit little somewhat about by into up down out over".split())

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id); data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id")
    comp = data.component_id.reindex(test).to_numpy(); rng = np.random.default_rng(0); comps = np.unique(comp); cidx = {c: np.where(comp == c)[0] for c in comps}
    draws = [np.concatenate([cidx[c] for c in rng.choice(comps, len(comps))]) for _ in range(a.boot)]; allix = np.arange(len(test))
    def ci(x, mask=None):
        x = np.asarray(x, float); x = np.where(mask, x, np.nan) if mask is not None else x
        v = [np.nanmean(x[d]) for d in draws if np.isfinite(x[d]).any()]
        return [float(np.nanmean(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(np.isfinite(x).sum())]
    def bci(stat):
        v = [stat(d) for d in draws]; return [float(stat(allix)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    out = {"_n": len(test), "_components": int(len(comps))}
    cand = pd.read_parquet(R / "manifests/cand_2afc_3pis.parquet"); cand = cand[cand.event_id.isin(set(test))]

    # ------------------------------------------------------------------ state_match
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu"); emb = lambda t: enc.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ref = emb([str(data.loc[e, "state"]) for e in test]); cd = cand.sort_values(["event_id", "d_rank"]); dE = emb(cd.d_text.astype(str)); dpos = {}
    for i, (e, k) in enumerate(zip(cd.event_id, cd.d_rank)): dpos.setdefault(e, []).append(i)
    sm, SM = {}, {}
    for t in SM_TAGS:
        f = R / "results/vl2" / t / "gen.csv"
        if not f.exists(): continue
        g = pd.read_csv(f).drop_duplicates("event_id", keep="last").set_index("event_id").reindex(test); st = g.state.fillna("").astype(str).str.strip()
        if g.text.notna().sum() < 0.95 * len(test): continue
        ge = emb([s if s else "." for s in st]); x = np.full(len(test), np.nan)
        for i, e in enumerate(test):
            if e not in dpos: continue
            if not st.iloc[i]: x[i] = 0.5; continue
            x[i] = float(np.mean([(ge[i] @ ref[i]) > (ge[i] @ dE[j]) if (ge[i] @ ref[i]) != (ge[i] @ dE[j]) else 0.5 for j in dpos[e]]))
        SM[t] = x; sm[t] = {"acc": ci(x), "empty": float((st == "").mean()), "cos_true": float(np.mean([ge[i] @ ref[i] for i in range(len(test)) if st.iloc[i]]))}
    for x_, y_ in SM_PAIRS:
        if x_ in SM and y_ in SM: sm[f"{x_}__minus__{y_}"] = ci(SM[x_] - SM[y_])
    for fa, fb in (("gbody", "gblank"), ("body", "blank"), ("face", "body"), ("fixed", "body")):
        ta, tb = [t for t in FAM[fa] if t in SM], [t for t in FAM[fb] if t in SM]
        if len(ta) == 3 and len(tb) == 3: sm[f"seedavg_{fa}__minus__{fb}"] = ci(np.mean([SM[t] for t in ta], 0) - np.mean([SM[t] for t in tb], 0))
    for f_, ts_ in FAM.items():
        v = [sm[t]["acc"][0] for t in ts_ if t in sm]
        if v: sm[f"seedavg_{f_}"] = {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "n_seeds": len(v)}
    out["state_match"] = sm
    for t in SM: print(f"state match {t:26s} {sm[t]['acc'][0]:.3f} [{sm[t]['acc'][1]:.3f}, {sm[t]['acc'][2]:.3f}] | empty state parts {sm[t]['empty']:.3f}")
    for k, v in sm.items():
        if "__minus__" in k: print(f"   {k.replace('_rot0_eval', '').replace('_eval', '').replace('__minus__', ' - '):34s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")

    # ------------------------------------------------------------------ readouts per moment
    def ev(tag, kind):
        f = R / "results/vl2" / tag / f"{kind}.csv"
        if not f.exists(): return None
        g = pd.read_csv(f); g = g.drop_duplicates(["event_id", "d_rank"] + (["order"] if "order" in g else []), keep="last")
        if g.event_id.nunique() < 0.95 * len(test): return None   # a run that is still being written is not analysed (as in test_extras.py)
        return g.groupby("event_id").a.mean().reindex(test).to_numpy(float)
    inter = {}
    for kind in ("letter", "lik"):
        x = {k: ev(t, kind) for k, t in (("tb", "r1g_rot0_eval"), ("tk", "r1blank_rot0_eval"), ("ub", "r0_rot0_eval"), ("uk", "r0blank_rot0_eval"))}
        if all(v is not None for v in x.values()):
            inter[kind] = {"tuned": ci(x["tb"] - x["tk"]), "untuned": ci(x["ub"] - x["uk"]), "interaction": ci((x["tb"] - x["tk"]) - (x["ub"] - x["uk"]))}
    for kind in ("letter", "lik"):   # the same contrast for the second backbone (Gemma 4 31B; one seed)
        x = {k: ev(t, kind) for k, t in (("tb", "g31body_rot0_eval"), ("tk", "g31blank_rot0_eval"), ("ub", "g31base_rot0_eval"), ("uk", "g31baseblank_rot0_eval"))}
        if all(v is not None for v in x.values()):
            inter["g" + kind] = {"tuned": ci(x["tb"] - x["tk"]), "untuned": ci(x["ub"] - x["uk"]), "interaction": ci((x["tb"] - x["tk"]) - (x["ub"] - x["uk"])), "tuning_body": ci(x["tb"] - x["ub"]), "tuning_blank": ci(x["tk"] - x["uk"])}
    out["interaction"] = inter; print("tuning x vision:", {k: {m: "%+.3f [%+.3f, %+.3f]" % tuple(v[:3]) for m, v in r.items()} for k, r in inter.items()})
    lm = {}   # letter readout: how much probability is on the two letters (a tuned model may prefer to begin its answer otherwise)
    for t in ["r0_rot0_eval", "r0blank_rot0_eval", "g31base_rot0_eval", "g31baseblank_rot0_eval"] + [t_ for f_ in ("blank", "body", "gblank", "gbody") for t_ in FAM[f_]]:
        f = R / "results/vl2" / t / "letter.csv"
        if f.exists():
            g = pd.read_csv(f)
            if g.event_id.nunique() < 0.95 * len(test): continue
            lm[t] = {"mass": float(g.ab_mass.mean()), "share_low": float((g.ab_mass < 0.5).mean()), "acc_high": float(g[g.ab_mass >= 0.5].a.mean())}
    out["letter_mass"] = lm

    # ------------------------------------------------------------------ pools and prior-adjusted pairs
    pool = cand.set_index(["event_id", "d_rank"]).pool; pools = {}
    def pairs(tag):   # accuracy per (event, distractor), mean over the two orders
        f = R / "results/vl2" / tag / "letter.csv"
        if not f.exists(): return None
        g = pd.read_csv(f).drop_duplicates(["event_id", "d_rank", "order"], keep="last"); return g.groupby(["event_id", "d_rank"]).a.mean()
    fz = pd.concat([pd.read_csv(f, usecols=["event_id", "condition", "d_rank", "order", "a"]) for f in sorted(glob.glob(str(R / "results/omni/e1_test/t2_shard*.csv")))]).dropna(subset=["a"])
    fz = fz[fz.event_id.isin(set(test))].drop_duplicates(["event_id", "condition", "d_rank", "order"], keep="last").groupby(["condition", "event_id", "d_rank"]).a.mean()
    P = {"body": pairs("r1g_rot0_eval"), "blank": pairs("r1blank_rot0_eval"), "face": pairs("r3g_rot0_eval"), "untuned": pairs("r0_rot0_eval")}
    for c in ("C0", "C1", "C2", "C3", "ORACLE"):
        if c in fz.index.get_level_values(0): P["frozen_" + c] = fz.loc[c]
    def pair_ci(s, sel):   # mean over the selected pairs, resampling components
        s = s[s.index.isin(sel)]; pe = s.groupby("event_id").agg(["sum", "count"]).reindex(test); su, cn = pe["sum"].to_numpy(float), pe["count"].to_numpy(float)
        st = lambda d: np.nansum(su[d]) / max(1.0, np.nansum(cn[d])); r = bci(st); return r + [int(np.nansum(cn))]
    sels = {"all": set(pool.index), **{p: set(pool.index[pool == p]) for p in ("interaction", "person", "cond")}}
    if "frozen_C0" in P: sels["prior_not_right"] = set(P["frozen_C0"].index[P["frozen_C0"] <= 0.5])
    for name, s in P.items():
        if s is not None: pools[name] = {k: pair_ci(s, sel) for k, sel in sels.items()}
    for x_, y_ in (("body", "blank"), ("face", "body"), ("frozen_C3", "frozen_C2"), ("frozen_ORACLE", "frozen_C3"), ("frozen_C1", "frozen_C0")):
        if P.get(x_) is not None and P.get(y_) is not None:
            d_ = (P[x_] - P[y_]).dropna(); pools[f"{x_}__minus__{y_}"] = {k: pair_ci(d_, sel) for k, sel in sels.items()}
    out["pools"] = pools; out["_pool_n"] = {k: len(v) for k, v in sels.items()}
    print("pairs per pool:", out["_pool_n"])
    for k in ("frozen_C0", "blank", "body", "body__minus__blank", "frozen_ORACLE__minus__frozen_C3", "frozen_C3__minus__frozen_C2"):
        if k in pools: print(f"   {k:34s} " + " | ".join(f"{s} {pools[k][s][0]:+.3f} [{pools[k][s][1]:+.3f}, {pools[k][s][2]:+.3f}]" for s in sels))

    # ------------------------------------------------------------------ leave-one-component-out of the main differences (seed averages)
    refc = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id"); PE = {}
    for ts_ in FAM.values():
        for t in ts_:
            if (R / "results/vl2" / t / "gen.csv").exists() and (R / "results/vl2" / t / "gen_cues.parquet").exists(): PE[t] = per_event(t, data, refc).reindex(test)
    loco = {}
    def f1m(tags, d): return float(np.mean([prf({k: PE[t]["llm_" + k].to_numpy(float)[d] for k in ("tp", "fp", "fn")})[2] for t in tags]))
    for fa, fb in (("body", "blank"), ("face", "body"), ("fixed", "body")):
        ta, tb = [t for t in FAM[fa] if t in PE], [t for t in FAM[fb] if t in PE]
        if len(ta) < 3 or len(tb) < 3: continue
        r = {}
        for m in ("letter", "tem"):
            if all(m in PE[t] for t in ta + tb):
                dd = np.nanmean([PE[t][m].to_numpy(float) for t in ta], 0) - np.nanmean([PE[t][m].to_numpy(float) for t in tb], 0); v = [float(np.nanmean(dd[comp != c])) for c in comps]
                r[m] = {"all": float(np.nanmean(dd)), "min": min(v), "max": max(v), "largest_share": float(max((comp == c).mean() for c in comps))}
        v = [f1m(ta, np.where(comp != c)[0]) - f1m(tb, np.where(comp != c)[0]) for c in comps]; r["cue_F1_llm"] = {"all": f1m(ta, allix) - f1m(tb, allix), "min": min(v), "max": max(v)}
        loco[f"{fa}__minus__{fb}"] = r
    out["loco"] = loco; print("leave-one-component-out:", {k: {m: "%+.3f (%+.3f to %+.3f)" % (v["all"], v["min"], v["max"]) for m, v in r.items()} for k, r in loco.items()})

    # ------------------------------------------------------------------ audit of the reference behaviour notes (all core events of the frozen test split and the tuned test set)
    ce = pd.read_parquet(R / "manifests/core_events.parquet").set_index("event_id"); part = pd.read_parquet(R / "manifests/partition.parquet").set_index("event_id")
    core = part.index[part.core]; words = lambda s: {w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in STOP and len(w) > 2}
    stem = lambda w: w[:5]
    aud = pd.DataFrame({"inferential": refc.n_inferential.reindex(core).fillna(0) > 0,
                        "state_word": [bool({stem(w) for w in words(ce.loc[e, "text_3p_v"])} & {stem(w) for w in words(ce.loc[e, "text_3p_is"])}) for e in core]}, index=core)
    aud["movement_only"] = ~aud.inferential & ~aud.state_word
    A = {"n_core": int(len(aud)), "inferential": float(aud.inferential.mean()), "state_word": float(aud.state_word.mean()), "movement_only": float(aud.movement_only.mean()),
         "test_n": len(test), "test_movement_only": float(aud.movement_only.reindex(test).mean())}
    fzt = pd.concat([pd.read_csv(f, usecols=["event_id", "condition", "d_rank", "order", "a"]) for f in sorted(glob.glob(str(R / "results/omni/e1_test/t2_shard*.csv")))]).dropna(subset=["a"])
    fzt = fzt.drop_duplicates(["event_id", "condition", "d_rank", "order"], keep="last").groupby(["event_id", "condition"]).a.mean().unstack()
    evs = sorted(fzt.index.intersection(core)); compf = ce.component_id.reindex(evs).to_numpy(); rng2 = np.random.default_rng(1); cf = np.unique(compf); ixf = {c: np.where(compf == c)[0] for c in cf}
    drf = [np.concatenate([ixf[c] for c in rng2.choice(cf, len(cf))]) for _ in range(a.boot)]; mo = aud.movement_only.reindex(evs).to_numpy(bool)
    def cif(x, mask):
        x = np.where(mask, np.asarray(x, float), np.nan); v = [np.nanmean(x[d]) for d in drf if np.isfinite(x[d]).any()]
        return [float(np.nanmean(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(np.isfinite(x).sum())]
    w = fzt.reindex(evs); A["frozen_n"] = len(evs); A["frozen_movement_only_n"] = int(mo.sum())
    for x_, y_ in (("ORACLE", "C3"), ("ORACLE", "C1"), ("C3", "C2")):
        d_ = (w[x_] - w[y_]).to_numpy(float); A[f"{x_}-{y_}"] = {"all": cif(d_, np.ones(len(evs), bool)), "movement_only": cif(d_, mo), "other": cif(d_, ~mo)}
    evf = sorted(glob.glob(str(R / "results/omni/ev_test/t2_shard*.csv")))
    if evf:
        e2 = pd.concat([pd.read_csv(f, usecols=["event_id", "condition", "d_rank", "order", "a"]) for f in evf]).dropna(subset=["a"]).drop_duplicates(["event_id", "condition", "d_rank", "order"], keep="last")
        e2 = e2.groupby(["event_id", "condition"]).a.mean().unstack().reindex(evs)
        if "OP_all" in e2 and "C1x" in e2:
            d_ = (e2["OP_all"] - e2["C1x"]).to_numpy(float); A["OP_all-C1x"] = {"all": cif(d_, np.ones(len(evs), bool)), "movement_only": cif(d_, mo), "other": cif(d_, ~mo)}
    out["audit"] = A; print("audit:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in A.items() if not isinstance(v, dict)})
    for k, v in A.items():
        if isinstance(v, dict): print(f"   {k:12s} all {'%+.3f [%+.3f, %+.3f]' % tuple(v['all'][:3])} | movement-only {'%+.3f [%+.3f, %+.3f]' % tuple(v['movement_only'][:3])} (n={v['movement_only'][3]}) | other {'%+.3f [%+.3f, %+.3f]' % tuple(v['other'][:3])}")

    # ------------------------------------------------------------------ T1: paired AUC difference muted video - transcript, per cue and condition
    t1f = sorted(glob.glob(str(R / "results/omni/e1_test/t1_shard*.csv"))); T1 = {}
    if t1f:
        from scipy.stats import rankdata
        t1 = pd.concat([pd.read_csv(f, usecols=["event_id", "condition", "cue", "p_yes"]) for f in t1f]).dropna(subset=["p_yes"]).drop_duplicates(["event_id", "condition", "cue"], keep="last")
        def auc(s, y):
            ok = np.isfinite(s); s, y = s[ok], y[ok]; n1, n0 = int(y.sum()), int((~y).sum())
            return np.nan if n1 == 0 or n0 == 0 else (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        cuesl = sorted(t1.cue.unique()); cond_ev = ce.condition
        for cue in cuesl:
            w1 = t1[t1.cue == cue].pivot(index="event_id", columns="condition", values="p_yes")
            if "V" not in w1 or "C1" not in w1 or f"llm_{cue}" not in refc: continue
            for cn in ("improvised", "naturalistic"):
                e1 = [e for e in w1.index if e in cond_ev.index and cond_ev[e] == cn and e in part.index and part.core[e] and part.split[e] == "test"]
                y = refc[f"llm_{cue}"].reindex(e1).fillna(False).to_numpy(bool); v_, c_ = w1.loc[e1, "V"].to_numpy(float), w1.loc[e1, "C1"].to_numpy(float); cc = ce.component_id.reindex(e1).to_numpy()
                un = np.unique(cc); ii = {c: np.where(cc == c)[0] for c in un}; rg = np.random.default_rng(2); bs = []
                for _ in range(min(a.boot, 1000)):
                    d = np.concatenate([ii[c] for c in rg.choice(un, len(un))]); bs.append(auc(v_[d], y[d]) - auc(c_[d], y[d]))
                T1[f"{cue}.{cn}"] = {"n_pos": int(y.sum()), "V": float(auc(v_, y)), "C1": float(auc(c_, y)), "d": float(auc(v_, y) - auc(c_, y)), "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5))}
        out["t1_paired"] = T1; print("T1 muted video - transcript, interval excludes zero (positive):", sum(1 for v in T1.values() if v["lo"] > 0), "of", len(T1), "cue-by-condition rows")
    (R / "results/vl2/review_rot0.json").write_text(json.dumps(out, indent=1)); print("written", R / "results/vl2/review_rot0.json"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
