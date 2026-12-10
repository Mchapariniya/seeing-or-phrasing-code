"""Shared helpers for the analysis scripts: cluster bootstrap over dyad components, AUC, loaders."""
from __future__ import annotations
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from si_root import ROOT


R = (ROOT / "pipeline")

def cluster_boot(values, comp, n, rng, stat=np.nanmean):
    values, comp = np.asarray(values, float), np.asarray(comp)
    comps = np.unique(comp); idx = {c: np.where(comp == c)[0] for c in comps}
    v = [stat(values[np.concatenate([idx[c] for c in rng.choice(comps, len(comps))])]) for _ in range(n)]
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

def mean_ci(values, comp, n, rng) -> dict:
    lo, hi = cluster_boot(values, comp, n, rng)
    return {"mean": float(np.nanmean(values)), "lo": lo, "hi": hi, "n": int(np.isfinite(np.asarray(values, float)).sum()), "components": int(len(np.unique(comp)))}

def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))) if len(pos) > 1 and len(neg) > 1 else float("nan")

def auc_ci(x, y, comp, n, rng) -> dict:
    x, y, comp = np.asarray(x, float), np.asarray(y, bool), np.asarray(comp)
    comps = np.unique(comp); idx = {c: np.where(comp == c)[0] for c in comps}; v = []
    for _ in range(n):
        ii = np.concatenate([idx[c] for c in rng.choice(comps, len(comps))]); v.append(auc(x[ii][y[ii]], x[ii][~y[ii]]))
    return {"auc": auc(x[y], x[~y]), "lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5)),
            "n_pos": int(y.sum()), "n_comp_pos": int(len(np.unique(comp[y])))}

def load_csvs(pattern: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(R / pattern)))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()

def t2_per_event(d: pd.DataFrame, cond_col: str = "condition") -> pd.DataFrame:
    """mean over option orders, then over distractors -> wide table event x condition"""
    d = d.drop_duplicates(["event_id", cond_col, "d_rank", "order"])
    g = d.groupby(["event_id", cond_col, "d_rank"]).a.mean().reset_index()
    return g.groupby(["event_id", cond_col]).a.mean().unstack()
