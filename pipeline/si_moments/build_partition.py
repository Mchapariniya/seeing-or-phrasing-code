#!/usr/bin/env python3
"""S0.2 Development / test partition by dyad component, plus seeded panels.
dev = one existing fold (default 4; folds are component-level and condition-balanced),
test = the other folds. Panels drawn from core events only, by seed, never by model score:
  panel500  250 per condition from test   (model ladder)
  panel100   50 per condition from panel500 (robustness: K sweep, order, candidate seeds)
  dev150     75 per condition from dev    (prompt / adapter / runtime decisions)
Writes manifests/partition.parquet and manifests/partition_report.json."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from si_root import ROOT


def sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.Index:
    ids = np.array(sorted(df.event_id))
    if len(ids) <= n:
        return pd.Index(ids)
    return pd.Index(rng.choice(ids, size=n, replace=False))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dev-fold", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--panel-per-cond", type=int, default=250)
    ap.add_argument("--robust-per-cond", type=int, default=50)
    ap.add_argument("--dev-per-cond", type=int, default=75)
    a = ap.parse_args()
    man = a.root / "pipeline" / "manifests"
    ce = pd.read_parquet(man / "core_events.parquet")
    ce["split"] = np.where(ce.fold == a.dev_fold, "dev", "test")
    dev, test = ce[ce.split == "dev"], ce[ce.split == "test"]
    # ---- leakage assertions (all events, not only core)
    people = lambda d: set(d.target_key) | set(d.partner_key)
    assert not (people(dev) & people(test)), "participant appears in both dev and test"
    assert not (set(dev.component_id) & set(test.component_id)), "component in both splits"
    rng = np.random.default_rng(a.seed)
    panel500, panel100, dev150 = set(), set(), set()
    for cond in ("improvised", "naturalistic"):
        pool = test[test.core & (test.condition == cond)]
        p = sample(pool, a.panel_per_cond, rng); panel500 |= set(p)
        panel100 |= set(sample(ce[ce.event_id.isin(p)], a.robust_per_cond, rng))
        dev150 |= set(sample(dev[dev.core & (dev.condition == cond)], a.dev_per_cond, rng))
    ce["panel500"] = ce.event_id.isin(panel500)
    ce["panel100"] = ce.event_id.isin(panel100)
    ce["dev150"] = ce.event_id.isin(dev150)
    out = ce[["event_id", "split", "fold", "core", "condition", "vendor", "vad_state", "component_id",
              "paired_1p_3p", "panel500", "panel100", "dev150"]]
    out.to_parquet(man / "partition.parquet", index=False)
    def desc(d: pd.DataFrame) -> dict:
        return {"events": int(len(d)), "components": int(d.component_id.nunique()),
                "participants": int(d.target_key.nunique()),
                "by_condition": d.condition.value_counts().to_dict(),
                "paired": int(d.paired_1p_3p.sum())}
    rep = {"dev_fold": a.dev_fold, "seed": a.seed,
           "dev_all": desc(dev), "dev_core": desc(dev[dev.core]),
           "test_all": desc(test), "test_core": desc(test[test.core]),
           "panel500": desc(ce[ce.panel500]), "panel100": desc(ce[ce.panel100]), "dev150": desc(ce[ce.dev150]),
           "panel500_vad_by_condition": pd.crosstab(ce[ce.panel500].condition, ce[ce.panel500].vad_state).to_dict(),
           "panel500_vendor_by_condition": pd.crosstab(ce[ce.panel500].condition, ce[ce.panel500].vendor).to_dict(),
           "panel500_largest_component_share": float(ce[ce.panel500].component_id.value_counts(normalize=True).iloc[0]),
           "test_core_components_by_condition": test[test.core].groupby("condition").component_id.nunique().to_dict(),
           "paired_in_test_core": int(test[test.core].paired_1p_3p.sum())}
    (man / "partition_report.json").write_text(json.dumps(rep, indent=1))
    print("=== S0.2 partition ===")
    print("leakage assertions passed: no participant or component in both splits")
    for k in ("dev_all", "dev_core", "test_all", "test_core", "panel500", "panel100", "dev150"):
        print(f"{k:10s}", rep[k])
    print("test core components by condition:", rep["test_core_components_by_condition"])
    print("panel500 vad x condition:\n", pd.crosstab(ce[ce.panel500].condition, ce[ce.panel500].vad_state))
    print("panel500 vendor x condition:\n", pd.crosstab(ce[ce.panel500].condition, ce[ce.panel500].vendor))
    print(f"panel500 largest component share {rep['panel500_largest_component_share']:.3f}")
    print("paired moments in test core:", rep["paired_in_test_core"])
    print("wrote", man / "partition.parquet")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
