#!/usr/bin/env python3
"""Phase 4 analysis for the omni runs (E1 / T3). Reads results/omni/<tag>/t2_shard*.csv and t1_shard*.csv.
T2: accuracy per condition (mean over orders, then distractors), cluster bootstrap over dyad components, the prespecified
contrast family with Holm-adjusted randomisation p-values, per condition / listening stratum / panel500 subset.
T1: per-cue AUC of p(yes) vs LLM-parsed citations on V with bootstrap CIs, next to C1, C0, SHUF, C4; support filter; verified subset.
  analysis_e1.py --tag e1_test [--boot 10000] [--subset panel500|test|all]"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from si_root import ROOT


R = (ROOT / "pipeline")
ORDER = ["C0", "C1", "C2", "C3", "C4", "V", "SHUF", "ORACLE"]
FAMILY = [("C3", "C2", "visual gain"), ("C3", "C4", "partner gain"), ("C2", "C1", "acoustic gain"), ("C4", "SHUF", "shuffled-video check"),
          ("ORACLE", "C3", "perception gap"), ("V", "C0", "muted video vs prior"), ("ORACLE", "C1", "oracle gain")]
CUES_T1 = ["head_nod", "head_shake", "head_tilt", "brows_raise", "brows_frown", "mouth_smile", "mouth_laugh", "hands_gesture",
           "hands_self_touch", "hands_clasp", "posture_lean_forward", "eyes_look_away"]

def cluster_boot(values: np.ndarray, comp: np.ndarray, n: int, rng, stat=np.nanmean) -> tuple[float, float]:
    comps = np.unique(comp); idx = {c: np.where(comp == c)[0] for c in comps}
    v = [stat(values[np.concatenate([idx[c] for c in rng.choice(comps, len(comps))])]) for _ in range(n)]
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

def perm_p(values: np.ndarray, comp: np.ndarray, n: int, rng) -> float:
    """two-sided component-level sign-flip randomisation test of a paired difference"""
    comps = np.unique(comp); obs = abs(np.nanmean(values)); cnt = 0
    for _ in range(n):
        flip = dict(zip(comps, rng.choice([-1, 1], len(comps))))
        s = np.array([flip[c] for c in comp]); cnt += abs(np.nanmean(values * s)) >= obs
    return (cnt + 1) / (n + 1)

def holm(ps: list[float]) -> list[float]:
    m = len(ps); order = np.argsort(ps); adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return list(adj)

def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))) if len(pos) > 1 and len(neg) > 1 else np.nan

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--perm", type=int, default=5000); ap.add_argument("--subset", default="all", choices=["all", "panel500", "panel100", "test"])
    ap.add_argument("--ref", default="3pis"); ap.add_argument("--model-dir", default="omni", help="results subfolder: omni (Qwen2.5-Omni) or ming")
    ap.add_argument("--tasks", default="t2,t1", help="which parts to analyse (use t1 when T2 was not run on this subset)")
    a = ap.parse_args()
    rng = np.random.default_rng(0); pd.set_option("display.width", 220)
    ce = pd.read_parquet(R / "manifests/core_events.parquet").set_index("event_id"); part = pd.read_parquet(R / "manifests/partition.parquet").set_index("event_id")
    out = R / "results" / a.model_dir / a.tag; rep = {"tag": a.tag, "subset": a.subset, "model_dir": a.model_dir}
    t2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(out / "t2_shard*.csv")))]) if glob.glob(str(out / "t2_shard*.csv")) and "t2" in a.tasks else pd.DataFrame()
    if len(t2):
        t2 = t2.drop_duplicates(["event_id", "condition", "d_rank", "order"])
        if a.subset != "all":
            keep = part[part[a.subset]].index if a.subset != "test" else part[part.core & (part.split == "test")].index
            t2 = t2[t2.event_id.isin(keep)]
        t2["cond_"] = t2.event_id.map(ce.condition); t2["comp"] = t2.event_id.map(ce.component_id); t2["vad"] = t2.event_id.map(ce.vad_state)
        g = t2.groupby(["event_id", "condition", "d_rank", "cond_", "comp", "vad"]).a.mean().reset_index()
        g = g.groupby(["event_id", "condition", "cond_", "comp", "vad"]).a.mean().reset_index()
        print(f"=== T2 ({a.ref}) tag={a.tag} subset={a.subset}: {g.event_id.nunique()} events, {g.comp.nunique()} components, ab_mass mean {t2.ab_mass.mean():.3f} ===")
        rows = []
        for c in ORDER:
            d = g[g.condition == c]
            if not len(d): continue
            lo, hi = cluster_boot(d.a.values, d.comp.values, a.boot, rng)
            eq = np.mean([d[d.cond_ == k].a.mean() for k in ("improvised", "naturalistic") if (d.cond_ == k).any()])
            rows.append({"cond": c, "acc": d.a.mean(), "ci_lo": lo, "ci_hi": hi, "equal_cond_mean": eq, "improvised": d[d.cond_ == "improvised"].a.mean(),
                         "naturalistic": d[d.cond_ == "naturalistic"].a.mean(), "listening": d[d.vad == "listening"].a.mean(), "speaking": d[d.vad == "speaking"].a.mean(), "n": len(d)})
        acc = pd.DataFrame(rows); print(acc.round(3).to_string(index=False)); rep["t2_accuracy"] = acc.round(4).to_dict("records")
        w = g.pivot(index="event_id", columns="condition", values="a"); meta = g.drop_duplicates("event_id").set_index("event_id").loc[w.index]
        fam = []
        for x, y, name in FAMILY:
            if x not in w or y not in w: continue
            d = (w[x] - w[y]).dropna(); cc = meta.comp.loc[d.index].values
            lo, hi = cluster_boot(d.values, cc, a.boot, rng); p = perm_p(d.values, cc, a.perm, rng)
            dl = d[meta.vad.loc[d.index] == "listening"]; ccl = meta.comp.loc[dl.index].values
            llo, lhi = cluster_boot(dl.values, ccl, a.boot, rng) if len(dl) > 10 else (np.nan, np.nan)
            fam.append({"contrast": f"{x}-{y}", "name": name, "delta": d.mean(), "ci_lo": lo, "ci_hi": hi, "p_perm": p,
                        "delta_listening": dl.mean() if len(dl) else np.nan, "list_lo": llo, "list_hi": lhi, "n": len(d)})
        fam = pd.DataFrame(fam); fam["p_holm"] = holm(list(fam.p_perm)) if len(fam) else []
        print("\nprespecified family (paired, cluster CI, sign-flip p, Holm):"); print(fam.round(4).to_string(index=False)); rep["t2_family"] = fam.round(5).to_dict("records")
    t1 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(out / "t1_shard*.csv")))]) if glob.glob(str(out / "t1_shard*.csv")) and "t1" in a.tasks else pd.DataFrame()
    if len(t1):
        t1 = t1.drop_duplicates(["event_id", "condition", "cue"])
        if a.subset != "all":
            keep = part[part[a.subset]].index if a.subset != "test" else part[part.core & (part.split == "test")].index
            t1 = t1[t1.event_id.isin(keep)]
        cm = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id")
        t1["cond_"] = t1.event_id.map(ce.condition); t1["comp"] = t1.event_id.map(ce.component_id)
        print(f"\n=== T1 tag={a.tag}: {t1.event_id.nunique()} events; AUC of p(yes) vs LLM citation; support >= 40 positives and >= 15 components ===")
        rows = []
        for cue in CUES_T1:
            for cond_ in ("improvised", "naturalistic"):
                r = {"cue": cue, "condition": cond_}
                for c in ("V", "C1", "C0", "SHUF", "C4", "C3"):
                    d = t1[(t1.cue == cue) & (t1.condition == c) & (t1.cond_ == cond_)].set_index("event_id")
                    if not len(d): continue
                    y = np.array(d.index.map(cm[f"llm_{cue}"]), bool); x = d.p_yes.values
                    if c == "V":   # support is defined on the primary (muted-video) row; other rows may cover fewer events
                        r["n_pos"], r["n_comp_pos"] = int(y.sum()), int(d.comp[y].nunique())
                    if y.sum() < 5 or (~y).sum() < 5: continue
                    r[c] = auc(x[y], x[~y])
                    if c == "V":
                        comps = d.comp.values; idx = {k: np.where(comps == k)[0] for k in np.unique(comps)}
                        v = []
                        for _ in range(min(a.boot, 2000)):
                            ii = np.concatenate([idx[k] for k in rng.choice(list(idx), len(idx))]); v.append(auc(x[ii][y[ii]], x[ii][~y[ii]]))
                        r["V_lo"], r["V_hi"] = float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
                        r["V_ll"] = auc(d.ll_statement.values[y], d.ll_statement.values[~y])
                r["supported"] = bool(r.get("n_pos", 0) >= 40 and r.get("n_comp_pos", 0) >= 15)
                r["perceived"] = bool(r.get("V_lo", 0) > 0.5 and r.get("V", 0) > r.get("C1", 1)) if r["supported"] else None
                rows.append(r)
        t1r = pd.DataFrame(rows); print(t1r.round(3).to_string(index=False)); rep["t1"] = t1r.round(4).to_dict("records")
    (out / f"analysis_{a.subset}.json").write_text(json.dumps(rep, indent=1, default=float)); print("\nwrote", out / f"analysis_{a.subset}.json")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
