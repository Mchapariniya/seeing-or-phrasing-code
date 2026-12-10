#!/usr/bin/env python3
"""Robustness of the event-based measures and judge scores to the judge model: the same test events (a fixed random subset) judged by the
main judge (results/vl2/<tag>/judge.parquet) and by a second, larger judge (judge_<suffix>.parquet, from judge_vl2.py --judge-model ... --suffix ...).
Reported: every measure per model under both judges, the model ranking under both (Kendall tau), the agreement per event (Spearman), and the
paired differences between models under both judges; cluster bootstrap over components.
 Output: results/vl2/judge_compare_<suffix>.json     judge_compare.py --suffix q32 [--tags a,b,...]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
from analysis_common import R
from score_vl2 import boot, prf_ev

TAGS = "r0_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r3g_rot0_eval,bench_omni_eval,bench_vl_eval"
PAIRS = [("r1g_rot0_eval", "r1blank_rot0_eval"), ("r3g_rot0_eval", "r1g_rot0_eval"), ("r1blank_rot0_eval", "r0_rot0_eval"), ("r1g_rot0_eval", "bench_vl_eval"), ("r1g_rot0_eval", "bench_omni_eval")]
VCK = ("correct", "detail", "context", "temporal")

def measures(j: pd.DataFrame) -> pd.DataFrame:
    """per-event measures exactly as in score_vl2.per_event"""
    ok = j.tp_gen.notna(); ng, nr = j.n_gen.clip(lower=0).where(ok), j.n_ref.where(ok)
    p = (j.tp_gen / ng.where(ng > 0)).fillna(0).where(ok); r = (j.tp_ref / nr.where(nr > 0)).fillna(0).where(ok); f = (2 * p * r / (p + r).where((p + r) > 0)).fillna(0).where(ok)
    lcs = (j.lcs / ng.where(ng > 0)).fillna(0).where(ok)
    e = pd.DataFrame({"ev_F": f, "tem": (lcs + f) / 2, "tp_gen": j.tp_gen.where(ok), "tp_ref": j.tp_ref.where(ok), "n_gen": ng, "n_ref": nr}, index=j.index)
    if "vc_correct" in j: e["vc_avg"] = j[[f"vc_{k}" for k in VCK]].mean(1)
    return e

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default="q32"); ap.add_argument("--tags", default=TAGS); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
    comp_all = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id").component_id; rng = np.random.default_rng(0)
    E = {}
    for t in a.tags.split(","):
        fa, fb = R / "results/vl2" / t / "judge.parquet", R / "results/vl2" / t / f"judge_{a.suffix}.parquet"
        if not (fa.exists() and fb.exists()): print("missing:", t); continue
        A = pd.read_parquet(fa).drop_duplicates("event_id", keep="last").set_index("event_id"); B = pd.read_parquet(fb).drop_duplicates("event_id", keep="last").set_index("event_id")
        ix = sorted(A.index.intersection(B.index)); E[t] = (measures(A.loc[ix]), measures(B.loc[ix]))
    assert E, "no tag has both judges"
    ix = sorted(set.intersection(*[set(v[0].index) for v in E.values()])); comp = comp_all.reindex(ix).to_numpy(); out = {"_n": len(ix), "_components": int(len(np.unique(comp))), "_suffix": a.suffix}
    print(f"{len(E)} models, {len(ix)} events judged by both, {out['_components']} components")
    def stats(e: pd.DataFrame) -> dict:
        e = e.loc[ix]; r = {m: boot({"x": e[m].to_numpy(float)}, comp, lambda c: np.nanmean(c["x"]), a.boot, rng) for m in ("tem", "ev_F", "vc_avg") if m in e}
        cols = {k: e[k].to_numpy(float) for k in ("tp_gen", "tp_ref", "n_gen", "n_ref")}; r["autodq_F"] = boot(cols, comp, lambda c: prf_ev(c)[2], a.boot, rng); return r
    for t, (A, B) in E.items():
        out[t] = {"main": stats(A), a.suffix: stats(B), "spearman": {m: float(spearmanr(A.loc[ix, m], B.loc[ix, m], nan_policy="omit")[0]) for m in ("tem", "ev_F", "vc_avg") if m in A and m in B}}
        print(f"{t:22s} event F {out[t]['main']['autodq_F'][0]:.3f} / {out[t][a.suffix]['autodq_F'][0]:.3f} | TEM {out[t]['main']['tem'][0]:.3f} / {out[t][a.suffix]['tem'][0]:.3f}"
              + (f" | VC {out[t]['main']['vc_avg'][0]:.2f} / {out[t][a.suffix]['vc_avg'][0]:.2f}" if "vc_avg" in out[t]["main"] and "vc_avg" in out[t][a.suffix] else "") + f" | per-event rho {out[t]['spearman']}")
    tags = list(E); out["_ranking"] = {}
    for m in ("autodq_F", "tem", "vc_avg"):
        if all(m in out[t]["main"] and m in out[t][a.suffix] for t in tags):
            x, y = [out[t]["main"][m][0] for t in tags], [out[t][a.suffix][m][0] for t in tags]
            out["_ranking"][m] = {"kendall_tau": float(kendalltau(x, y)[0]), "order_main": [tags[i] for i in np.argsort(x)[::-1]], f"order_{a.suffix}": [tags[i] for i in np.argsort(y)[::-1]]}
            print(f"ranking {m}: tau {out['_ranking'][m]['kendall_tau']:.2f} | main {out['_ranking'][m]['order_main']} | {a.suffix} {out['_ranking'][m]['order_' + a.suffix]}")
    for x, y in PAIRS:
        if x in E and y in E:
            r = {}
            for name, k in (("main", 0), (a.suffix, 1)):
                X, Y = E[x][k].loc[ix], E[y][k].loc[ix]; r[name] = {m: boot({"x": (X[m] - Y[m]).to_numpy(float)}, comp, lambda c: np.nanmean(c["x"]), a.boot, rng) for m in ("tem", "ev_F", "vc_avg") if m in X and m in Y}
            out[f"{x}__minus__{y}"] = r
            print(f"{x} - {y}: TEM main {'%+.3f [%+.3f, %+.3f]' % r['main']['tem']} | {a.suffix} {'%+.3f [%+.3f, %+.3f]' % r[a.suffix]['tem']}")
    (R / "results/vl2" / f"judge_compare_{a.suffix}.json").write_text(json.dumps(out, indent=1)); print("written"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
