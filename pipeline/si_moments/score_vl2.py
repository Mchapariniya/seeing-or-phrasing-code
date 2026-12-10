#!/usr/bin/env python3
"""Score FaceDyn evaluations (outputs of eval_vl2.py, optionally parse_gen_cues.py) on their evaluation fold.
Per tag, with 95% cluster-bootstrap intervals over dyad components:
  state 2AFC, letter readout   mean over both option orders and three distractors (as for the frozen models)
  state 2AFC, likelihood       true state more likely than the distractor after the model's own behaviour line
  format                       share of generations with a non-empty Behaviour and State part
  cue P / R / F1               micro over the 35 ontology cues, generated vs reference behaviour, both read by the frozen parser
                               (kw_ = keyword parser, shown as a parser-free check)
  ROUGE-L (F1), CIDEr          behaviour and state lines against the single human reference (idf from the references of the scored fold)
With --base <tag>: paired differences tag - base on the events both have.
  score_vl2.py --tags r0_rot0_eval,r1_rot0_eval --base r0_rot0_eval"""
from __future__ import annotations
import argparse, json, math, re
from collections import Counter
import numpy as np, pandas as pd
from analysis_common import R
from cue_ontology import CUE_KEYS

def toks(s) -> list[str]: return re.findall(r"[a-z0-9']+", str(s).lower()) if isinstance(s, str) else []

def rouge_l(h: list[str], r: list[str]) -> float:
    if not h or not r: return 0.0
    prev = [0] * (len(r) + 1)
    for x in h:
        cur = [0]
        for j, y in enumerate(r): cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    l = prev[-1]; p, q = l / len(h), l / len(r)
    return 2 * p * q / (p + q) if l else 0.0

def ngrams(t: list[str], n: int) -> Counter: return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))

def cider(hyps: list[list[str]], refs: list[list[str]]) -> np.ndarray:
    """CIDEr (Vedantam et al. 2015) with one reference per item, n = 1..4, x10; idf from the reference set"""
    N = len(refs); out = np.zeros(N)
    for n in range(1, 5):
        rc = [ngrams(r, n) for r in refs]; df = Counter(g for c in rc for g in c)
        def vec(c: Counter) -> dict: return {g: v * math.log(N / max(1, df.get(g, 0))) for g, v in c.items()}
        for i, (h, r) in enumerate(zip(hyps, rc)):
            a, b = vec(ngrams(h, n)), vec(r); na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
            if na > 0 and nb > 0: out[i] += sum(v * b.get(g, 0.0) for g, v in a.items()) / (na * nb)
    return 10 * out / 4

def boot(cols: dict, comp: np.ndarray, stat, n: int, rng) -> tuple[float, float, float]:
    comps = np.unique(comp); idx = {c: np.where(comp == c)[0] for c in comps}; v = []
    for _ in range(n):
        ii = np.concatenate([idx[c] for c in rng.choice(comps, len(comps))]); v.append(stat({k: x[ii] for k, x in cols.items()}))
    return float(stat(cols)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

def prf(c: dict) -> tuple[float, float, float]:
    tp, fp, fn = c["tp"].sum(), c["fp"].sum(), c["fn"].sum(); p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def per_event(tag: str, data: pd.DataFrame, ref_cues: pd.DataFrame) -> pd.DataFrame:
    d = R / "results/vl2" / tag; g = pd.read_csv(d / "gen.csv").drop_duplicates("event_id", keep="last").set_index("event_id")
    e = data.loc[data.index.intersection(g.index), ["component_id", "behaviour", "state", "vad_state", "condition"]].copy(); g = g.loc[e.index]
    e["fmt"] = ((g.behaviour.fillna("").str.strip() != "") & (g.state.fillna("").str.strip() != "")).astype(float)
    for part in ("behaviour", "state"):
        h, r = [toks(x) for x in g[part]], [toks(x) for x in e[part]]
        e[f"rouge_{part}"] = [rouge_l(a, b) for a, b in zip(h, r)]; e[f"cider_{part}"] = cider(h, r); e[f"len_{part}"] = [len(x) for x in h]
    if (d / "letter.csv").exists():
        l = pd.read_csv(d / "letter.csv").drop_duplicates(["event_id", "d_rank", "order"]); e["letter"] = l.groupby(["event_id", "d_rank"]).a.mean().groupby("event_id").mean().reindex(e.index)
        e["ab_mass"] = l.groupby("event_id").ab_mass.mean().reindex(e.index)
    if (d / "lik.csv").exists():
        k = pd.read_csv(d / "lik.csv").drop_duplicates(["event_id", "d_rank"]); e["lik"] = k.groupby("event_id").a.mean().reindex(e.index)
    if (d / "gen_cues.parquet").exists():
        c = pd.read_parquet(d / "gen_cues.parquet").drop_duplicates("event_id", keep="last").set_index("event_id").reindex(e.index)
        for pre in ("llm", "kw"):
            H = c[[f"{pre}_{k}" for k in CUE_KEYS]].fillna(False).to_numpy(bool); T = ref_cues.reindex(e.index)[[f"{pre}_{k}" for k in CUE_KEYS]].fillna(False).to_numpy(bool)
            e[f"{pre}_tp"], e[f"{pre}_fp"], e[f"{pre}_fn"] = (H & T).sum(1), (H & ~T).sum(1), (~H & T).sum(1)
        e["n_cues_gen"] = c[[f"llm_{k}" for k in CUE_KEYS]].fillna(False).sum(1).astype(float); e["parse_ok"] = c.parse_ok.fillna(False).astype(float)
    if (d / "judge.parquet").exists():   # measures of arXiv 2501.07978 with a local judge (judge_vl2.py); events without reference events are not scored
        j = pd.read_parquet(d / "judge.parquet").drop_duplicates("event_id", keep="last").set_index("event_id").reindex(e.index); ok = j.tp_gen.notna()
        ng, nr = j.n_gen.clip(lower=0).where(ok), j.n_ref.where(ok); e["ev_tp_gen"], e["ev_tp_ref"], e["ev_n_gen"], e["ev_n_ref"] = j.tp_gen.where(ok), j.tp_ref.where(ok), ng, nr
        p = (j.tp_gen / ng.where(ng > 0)).fillna(0).where(ok); r = (j.tp_ref / nr.where(nr > 0)).fillna(0).where(ok); f = (2 * p * r / (p + r).where((p + r) > 0)).fillna(0).where(ok)
        lcs_m = (j.lcs / ng.where(ng > 0)).fillna(0).where(ok); e["ev_F_per_event"] = f; e["lcs"] = lcs_m; e["tem"] = (lcs_m + f) / 2; e["n_events_gen"] = ng
        for k in ("correct", "detail", "context", "temporal"):
            if f"vc_{k}" in j: e[f"vc_{k}"] = j[f"vc_{k}"]
        if "vc_correct" in j: e["vc_avg"] = j[[f"vc_{k}" for k in ("correct", "detail", "context", "temporal")]].mean(1)
    return e

def prf_ev(c: dict) -> tuple[float, float, float]:
    k = np.isfinite(c["tp_gen"]); p = c["tp_gen"][k].sum() / max(1, c["n_gen"][k].sum()); r = c["tp_ref"][k].sum() / max(1, c["n_ref"][k].sum())
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

MEANS = ["letter", "lik", "fmt", "rouge_behaviour", "cider_behaviour", "rouge_state", "cider_state", "tem", "lcs", "vc_avg", "vc_correct", "vc_detail", "vc_context", "vc_temporal",
         "ev_F_per_event", "n_events_gen", "len_behaviour", "len_state", "n_cues_gen", "ab_mass"]
N_DIFF = 14   # the first N_DIFF measures are also reported as paired differences

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", required=True); ap.add_argument("--base", default=""); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out", default="", help="name of the output json in results/vl2 (default: derived from the tags)"); a = ap.parse_args()
    data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); ref = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id")
    rng = np.random.default_rng(0); n_test = int((pd.read_parquet(R / "manifests/facedyn_split.parquet").split == "test").sum())
    def complete(t: str) -> bool:   # a run that is still writing its answers is not scored
        f = R / "results/vl2" / t / "gen.csv"
        return f.exists() and f.stat().st_size > 50 and len(pd.read_csv(f, usecols=["event_id"]).drop_duplicates()) >= 0.95 * n_test
    tags = [t for t in a.tags.split(",") if complete(t)]
    print("scored:", tags, "| missing or incomplete:", [t for t in a.tags.split(",") if t not in tags]); ev = {t: per_event(t, data, ref) for t in tags}; res = {}
    for t, e in ev.items():
        comp = e.component_id.to_numpy(); r = {"n_events": int(len(e)), "components": int(len(np.unique(comp)))}
        for m in MEANS:
            if m in e: r[m] = boot({"x": e[m].to_numpy(float)}, comp, lambda c: np.nanmean(c["x"]), a.boot, rng)
        for pre in ("llm", "kw"):
            if f"{pre}_tp" in e:
                cols = {k: e[f"{pre}_{k}"].to_numpy(float) for k in ("tp", "fp", "fn")}
                for i, nm in enumerate(("P", "R", "F1")): r[f"cue_{nm}_{pre}"] = boot(cols, comp, lambda c, i=i: prf(c)[i], a.boot, rng)
        if "ev_tp_gen" in e:
            cols = {k: e[f"ev_{k}"].to_numpy(float) for k in ("tp_gen", "tp_ref", "n_gen", "n_ref")}
            for i, nm in enumerate(("P", "R", "F")): r[f"autodq_{nm}"] = boot(cols, comp, lambda c, i=i: prf_ev(c)[i], a.boot, rng)
            r["n_judged"] = int(np.isfinite(cols["tp_gen"]).sum())
        for sub, col in (("listening", "vad_state"), ("speaking", "vad_state"), ("improvised", "condition"), ("naturalistic", "condition")):
            s = e[e[col] == sub]
            if len(s) and "letter" in s: r[f"letter_{sub}"] = boot({"x": s.letter.to_numpy(float)}, s.component_id.to_numpy(), lambda c: np.nanmean(c["x"]), a.boot, rng) + (int(len(s)),)
        res[t] = r; print(f"\n== {t}: {r['n_events']} events, {r['components']} components")
        for k, v in r.items():
            if isinstance(v, tuple): print(f"  {k:22s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" + (f"  n={v[3]}" if len(v) > 3 else ""))
    for base in [x for x in a.base.split(",") if x in ev]:
        b = ev[base]
        for t, e in ev.items():
            if t == base: continue
            ix = e.index.intersection(b.index); x, y = e.loc[ix], b.loc[ix]; comp = x.component_id.to_numpy(); r = {"n_events": int(len(ix))}
            for m in MEANS[:N_DIFF]:
                if m in x and m in y: r[m] = boot({"x": (x[m] - y[m]).to_numpy(float)}, comp, lambda c: np.nanmean(c["x"]), a.boot, rng)
            for sub, col in (("listening", "vad_state"), ("speaking", "vad_state"), ("improvised", "condition"), ("naturalistic", "condition")):
                k = (x[col] == sub).to_numpy()
                if k.sum() and "letter" in x and "letter" in y: r[f"letter_{sub}"] = boot({"x": (x.letter - y.letter).to_numpy(float)[k]}, comp[k], lambda c: np.nanmean(c["x"]), a.boot, rng)
            if "ev_tp_gen" in x and "ev_tp_gen" in y:
                cols = {f"{s}{k}": z[f"ev_{k}"].to_numpy(float) for s, z in (("a", x), ("b", y)) for k in ("tp_gen", "tp_ref", "n_gen", "n_ref")}
                for i, nm in enumerate(("P", "R", "F")):
                    r[f"autodq_{nm}"] = boot(cols, comp, lambda c, i=i: prf_ev({k: c["a" + k] for k in ("tp_gen", "tp_ref", "n_gen", "n_ref")})[i] - prf_ev({k: c["b" + k] for k in ("tp_gen", "tp_ref", "n_gen", "n_ref")})[i], a.boot, rng)
            if "llm_tp" in x and "llm_tp" in y:
                cols = {f"{s}{k}": z[f"llm_{k}"].to_numpy(float) for s, z in (("a", x), ("b", y)) for k in ("tp", "fp", "fn")}
                for i, nm in enumerate(("P", "R", "F1")):
                    r[f"cue_{nm}_llm"] = boot(cols, comp, lambda c, i=i: prf({k: c["a" + k] for k in ("tp", "fp", "fn")})[i] - prf({k: c["b" + k] for k in ("tp", "fp", "fn")})[i], a.boot, rng)
            res[f"{t}__minus__{base}"] = r; print(f"\n== {t} - {base}: {len(ix)} paired events")
            for k, v in r.items():
                if isinstance(v, tuple): print(f"  {k:22s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    out = R / "results/vl2" / (a.out or "score_" + "_".join(a.tags.split(","))[:80] + ".json"); out.write_text(json.dumps(res, indent=1)); print(f"\nwritten {out}"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
