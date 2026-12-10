#!/usr/bin/env python3
"""Sensitivity of the direct score of the generated state sentence (review_extras.py, state_match) to the comparison model: the same score
with an entailment model in place of the sentence-embedding model. A generated state sentence matches if its two-way entailment probability
(DeBERTa-large-MNLI; mean of generated -> note and note -> generated) is higher with the observer's state note of the moment than with the
distractor note; mean over the distractors, an empty state part counts 0.5, exact ties count 0.5. Same tags, pairs, seed averages and
bootstrap over components as review_extras.py. Fixed test set.
  out: results/vl2/review_nli_rot0.json
  state_match_nli.py [--limit N]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from analysis_common import R
from review_extras import FAM, SM_TAGS, SM_PAIRS

def main() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id); test = test[:a.limit] if a.limit else test
    data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); comp = data.component_id.reindex(test).to_numpy()
    rng = np.random.default_rng(0); comps = np.unique(comp); cidx = {c: np.where(comp == c)[0] for c in comps}
    draws = [np.concatenate([cidx[c] for c in rng.choice(comps, len(comps))]) for _ in range(a.boot)]
    def ci(x):
        x = np.asarray(x, float); v = [np.nanmean(x[d]) for d in draws if np.isfinite(x[d]).any()]
        return [float(np.nanmean(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(np.isfinite(x).sum())]
    cand = pd.read_parquet(R / "manifests/cand_2afc_3pis.parquet"); cand = cand[cand.event_id.isin(set(test))].sort_values(["event_id", "d_rank"])
    dist = {e: list(g.d_text.astype(str)) for e, g in cand.groupby("event_id")}
    dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
    nli = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-large-mnli").to(dev).eval()
    ent = [i for i, l in nli.config.id2label.items() if l.lower().startswith("entail")][0]
    def entail(pairs):
        out = []
        for i in range(0, len(pairs), 128):
            b = pairs[i:i + 128]; enc = tok([p for p, _ in b], [h for _, h in b], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            with torch.inference_mode(): out.append(torch.softmax(nli(**enc).logits.float(), -1)[:, ent].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
    sm, SM = {}, {}
    for t in SM_TAGS:
        f = R / "results/vl2" / t / "gen.csv"
        if not f.exists(): continue
        g = pd.read_csv(f).drop_duplicates("event_id", keep="last").set_index("event_id").reindex(test); st = g.state.fillna("").astype(str).str.strip()
        if not a.limit and g.text.notna().sum() < 0.95 * len(test): continue
        pairs, where = [], []
        for i, e in enumerate(test):
            if e not in dist or not st.iloc[i]: continue
            for other in [str(data.loc[e, "state"])] + dist[e]: pairs += [(st.iloc[i], other), (other, st.iloc[i])]
            where.append((i, len(dist[e])))
        p = entail(pairs); p = (p[0::2] + p[1::2]) / 2; x = np.full(len(test), np.nan); k = 0
        for i, e in enumerate(test):
            if e in dist and not st.iloc[i]: x[i] = 0.5
        for i, nd in where:
            s_true, s_d = p[k], p[k + 1:k + 1 + nd]; k += 1 + nd
            x[i] = float(np.mean(np.where(s_true > s_d, 1.0, np.where(s_true == s_d, 0.5, 0.0))))
        SM[t] = x; sm[t] = {"acc": ci(x), "empty": float((st == "").mean())}
        print(f"state match (entailment) {t:26s} {sm[t]['acc'][0]:.3f} [{sm[t]['acc'][1]:.3f}, {sm[t]['acc'][2]:.3f}]", flush=True)
    for x_, y_ in SM_PAIRS:
        if x_ in SM and y_ in SM: sm[f"{x_}__minus__{y_}"] = ci(SM[x_] - SM[y_])
    for fa, fb in (("body", "blank"), ("face", "body"), ("fixed", "body")):
        ta, tb = [t for t in FAM[fa] if t in SM], [t for t in FAM[fb] if t in SM]
        if len(ta) == 3 and len(tb) == 3: sm[f"seedavg_{fa}__minus__{fb}"] = ci(np.mean([SM[t] for t in ta], 0) - np.mean([SM[t] for t in tb], 0))
    for f_, ts_ in FAM.items():
        v = [sm[t]["acc"][0] for t in ts_ if t in sm]
        if v: sm[f"seedavg_{f_}"] = {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "n_seeds": len(v)}
    for k_, v in sm.items():
        if "__minus__" in k_: print(f"  {k_}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if not a.limit: (R / "results/vl2/review_nli_rot0.json").write_text(json.dumps({"_n": len(test), "state_match_nli": sm}, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
