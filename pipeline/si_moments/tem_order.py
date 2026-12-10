#!/usr/bin/env python3
"""How much does TEM depend on the ORDER of the events? (revision, M5.) TEM = (LCS / generated events + event F) / 2, where LCS is the
longest common subsequence of the generated and the reference event list. Here LCS is recomputed from the stored judge outputs
(judge_raw.jsonl: both event lists and the relation of every pair) after the generated events are put in a random order (mean over 20
fixed permutations). If a model's event order carried information, TEM falls under the permutation. Also: the share of answers with at
least two matched events, the only ones whose LCS can depend on order. No model run. Fixed test set, bootstrap over components.
  out: results/vl2/tem_order_rot0.json
  tem_order.py"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from analysis_common import R
from judge_vl2 import parse_relations, lcs
from review_extras import FAM

TAGS = ["r0_rot0_eval", "base_const_eval", "base_retr_eval", "bench_omni_eval", "bench_vl_eval", "bench_vl32_eval"] + [t for v in FAM.values() for t in v]

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--perms", type=int, default=20); a = ap.parse_args()
    sp = pd.read_parquet(R / "manifests/facedyn_split.parquet"); test = sorted(sp[sp.split == "test"].event_id); data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id")
    comp = data.component_id.reindex(test).to_numpy(); rng = np.random.default_rng(0); comps = np.unique(comp); cidx = {c: np.where(comp == c)[0] for c in comps}
    draws = [np.concatenate([cidx[c] for c in rng.choice(comps, len(comps))]) for _ in range(a.boot)]
    def ci(x):
        x = np.asarray(x, float); v = [np.nanmean(x[d]) for d in draws if np.isfinite(x[d]).any()]
        return [float(np.nanmean(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(np.isfinite(x).sum())]
    pr = np.random.default_rng(1); pos = {e: i for i, e in enumerate(test)}; T, out = {}, {}
    for t in TAGS:
        f = R / "results/vl2" / t / "judge_raw.jsonl"
        if not f.exists(): continue
        rows = {}
        for line in f.open():
            r = json.loads(line); rows[r["event_id"]] = r          # the last record of an event counts
        own, shuf, two = np.full(len(test), np.nan), np.full(len(test), np.nan), np.full(len(test), np.nan); mism = 0
        stored = pd.read_parquet(R / "results/vl2" / t / "judge.parquet").drop_duplicates("event_id", keep="last").set_index("event_id")
        for e, r in rows.items():
            if e not in pos: continue
            ge, re_ = r["gen_events"], r["ref_events"]
            if ge is None or not re_: continue
            if not ge: own[pos[e]] = shuf[pos[e]] = 0.0; two[pos[e]] = 0.0; continue
            M = parse_relations(r["relations"], ge, re_) if r.get("relations") else None
            if M is None: M = np.zeros((len(ge), len(re_)), bool)
            p_ = M.any(1).sum() / len(ge); rc = M.any(0).sum() / len(re_); F = 2 * p_ * rc / (p_ + rc) if p_ + rc > 0 else 0.0
            l0 = lcs(M); mism += int(e in stored.index and stored.loc[e, "lcs"] == stored.loc[e, "lcs"] and int(stored.loc[e, "lcs"]) != l0)
            ls = np.mean([lcs(M[pr.permutation(len(ge))]) for _ in range(a.perms)])
            own[pos[e]] = (l0 / len(ge) + F) / 2; shuf[pos[e]] = (ls / len(ge) + F) / 2; two[pos[e]] = float(M.any(1).sum() >= 2)
        T[t] = (own, shuf); out[t] = {"tem": ci(own), "tem_shuffled": ci(shuf), "own_minus_shuffled": ci(own - shuf), "two_or_more_matched": float(np.nanmean(two)), "lcs_differs_from_stored": mism}
        print(f"{t:26s} TEM {out[t]['tem'][0]:.3f} | events shuffled {out[t]['tem_shuffled'][0]:.3f} | difference {out[t]['own_minus_shuffled'][0]:+.4f} [{out[t]['own_minus_shuffled'][1]:+.4f}, {out[t]['own_minus_shuffled'][2]:+.4f}] | answers with >= 2 matched events {out[t]['two_or_more_matched']:.3f} | lcs differs from stored {mism}")
    for fa, fb in (("body", "blank"), ("face", "body"), ("fixed", "body")):
        ta, tb = [t for t in FAM[fa] if t in T], [t for t in FAM[fb] if t in T]
        if len(ta) == 3 and len(tb) == 3:
            for k, nm in ((0, "tem"), (1, "tem_shuffled")):
                out[f"seedavg_{fa}__minus__{fb}__{nm}"] = ci(np.nanmean([T[t][k] for t in ta], 0) - np.nanmean([T[t][k] for t in tb], 0))
            print(f"seed average {fa} - {fb}: TEM {out[f'seedavg_{fa}__minus__{fb}__tem'][0]:+.3f} | with shuffled events {out[f'seedavg_{fa}__minus__{fb}__tem_shuffled'][0]:+.3f} [{out[f'seedavg_{fa}__minus__{fb}__tem_shuffled'][1]:+.3f}, {out[f'seedavg_{fa}__minus__{fb}__tem_shuffled'][2]:+.3f}]")
    (R / "results/vl2/tem_order_rot0.json").write_text(json.dumps(out, indent=1)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
