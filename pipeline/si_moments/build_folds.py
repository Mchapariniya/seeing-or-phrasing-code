#!/usr/bin/env python3
"""Stage 1b: dyad-component folds (proposal section 5, "Splits").

Build the participant graph over the annotated interactions (edges = shared
interaction), take connected components, and assign whole components to five
folds, balancing component count, event count, condition and vendor.
The participants who appear in both improvised/test and naturalistic/train
(5 expected) are pinned into one fold.

Adds `component_id` and `fold` columns to the moment table.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

FILE_ID_RE = re.compile(r"^V(\d+)_S(\d+)_I(\d+)_P(\w+)$")
N_FOLDS = 5


def vq_key(file_id: str) -> str:
    m = FILE_ID_RE.match(file_id)
    v, p = m.group(1), m.group(4)
    core, suf = (p[:-1], p[-1]) if p[-1:].isalpha() else (p, "")
    return f"V{int(v):02d}_P{int(core):04d}{suf}"


class DSU:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment-table", type=Path, required=True)
    ap.add_argument("--acq", type=Path, required=True)
    ap.add_argument("--filelist", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.moment_table)
    acq = list(csv.DictReader(args.acq.open()))

    # ---- participant graph over annotated interactions ----
    dsu = DSU()
    by_ikey: dict[str, list[str]] = defaultdict(list)
    for r in acq:
        by_ikey[r["interaction_key"]].append(r["file_id"])
    for ikey, fids in by_ikey.items():
        keys = [vq_key(f) for f in fids]
        for k in keys[1:]:
            dsu.union(keys[0], k)

    participants = sorted({vq_key(r["file_id"]) for r in acq})
    comp_root = {p: dsu.find(p) for p in participants}
    roots = sorted(set(comp_root.values()))
    comp_id = {root: f"C{idx:03d}" for idx, root in enumerate(roots)}
    part_comp = {p: comp_id[r] for p, r in comp_root.items()}
    print(f"participants: {len(participants)}, components: {len(roots)} "
          f"(proposal: 98)")

    # ---- cross-split participants (improvised/test <-> naturalistic/train) ----
    imp_test, nat_train = set(), set()
    for r in csv.DictReader(args.filelist.open()):
        k = vq_key(r["file_id"])
        if r["label"] == "improvised" and r["split"] == "test":
            imp_test.add(k)
        elif r["label"] == "naturalistic" and r["split"] == "train":
            nat_train.add(k)
    cross = sorted(imp_test & nat_train)
    cross_in_graph = [p for p in cross if p in part_comp]
    print(f"cross-split participants: {len(cross)} (proposal: 5); "
          f"in annotated graph: {len(cross_in_graph)}")

    # ---- per-component stats from the moment table ----
    df["component_id"] = df["target_key"].map(part_comp)
    stats: dict[str, Counter] = defaultdict(Counter)
    for comp, grp in df.groupby("component_id"):
        stats[comp]["events"] = len(grp)
        stats[comp]["paired"] = int(grp["paired_1p_3p"].sum())
        for cond, n in grp["condition"].value_counts().items():
            stats[comp][f"cond:{cond}"] = n
        for ven, n in grp["vendor"].value_counts().items():
            stats[comp][f"vendor:{ven}"] = n

    # components with no events (participants only as partners) still need folds
    for comp in comp_id.values():
        stats.setdefault(comp, Counter())

    # ---- pin cross-split components into one fold ----
    pinned = sorted({part_comp[p] for p in cross_in_graph})

    # ---- greedy balanced assignment (deterministic) ----
    load: list[Counter] = [Counter() for _ in range(N_FOLDS)]
    assign: dict[str, int] = {}

    def put(comp: str, fold: int) -> None:
        assign[comp] = fold
        load[fold].update(stats[comp])
        load[fold]["components"] += 1

    for comp in pinned:
        put(comp, 0)

    # balance dimensions: squared normalized load across events, paired
    # events, condition and vendor counts (targets = totals / N_FOLDS)
    totals: Counter = Counter()
    for c in stats:
        totals.update(stats[c])
    dims = sorted(k for k in totals
                  if k.startswith(("events", "paired", "cond:", "vendor:")))
    target = {d: max(totals[d] / N_FOLDS, 1.0) for d in dims}

    remaining = sorted((c for c in stats if c not in assign),
                       key=lambda c: (-stats[c]["events"], c))
    for comp in remaining:
        def cost(fold: int) -> tuple:
            ld, s = load[fold], stats[comp]
            sq = sum(((ld[d] + s[d]) / target[d]) ** 2 for d in dims)
            return (sq, ld["components"], fold)
        put(comp, min(range(N_FOLDS), key=cost))

    df["fold"] = df["component_id"].map(assign)

    # ---- report ----
    rep = {"n_participants": len(participants), "n_components": len(roots),
           "cross_split_participants": cross,
           "pinned_components": pinned,
           "fold_summary": []}
    for f in range(N_FOLDS):
        sub = df[df["fold"] == f]
        rep["fold_summary"].append({
            "fold": f,
            "components": sum(1 for c, ff in assign.items() if ff == f),
            "events": len(sub),
            "improvised": int((sub["condition"] == "improvised").sum()),
            "naturalistic": int((sub["condition"] == "naturalistic").sum()),
            "paired_1p3p": int(sub["paired_1p_3p"].sum()),
        })
    print(json.dumps(rep["fold_summary"], indent=2))

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "moment_table.parquet", index=False)
    df.to_csv(args.out / "moment_table.csv", index=False)
    pd.DataFrame(
        [{"participant_key": p, "component_id": c, "fold": assign[c]}
         for p, c in sorted(part_comp.items())]
    ).to_csv(args.out / "participant_folds.csv", index=False)
    (args.out / "folds_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"updated moment table + participant_folds.csv -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
