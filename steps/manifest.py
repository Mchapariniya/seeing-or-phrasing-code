#!/usr/bin/env python3
"""Manifests of the steps: what a step produced, in a form that can be compared between two machines.

  python steps/manifest.py write <step> <spec.json> [<spec2.json> ...]   writes manifests_out/<step>.json (the specs are merged)
  python steps/manifest.py check <step>                 compares manifests_out/<step>.json with expected/<step>.json (the author's runs)

A spec is a JSON object {"name": entry, ...}; every entry has a "kind":
  {"kind": "count", "glob": "data/facedyn/frames/*.npz"}                      number of files matching a pattern below the project root
  {"kind": "ids", "file": "pipeline/manifests/x.parquet", "column": "event_id", "where": {"split": "test"}}
                                                                               sorted values of one column (optionally of the rows that match): count and sha256
  {"kind": "sha256", "files": ["pipeline/manifests/facedyn_split.parquet"]}   checksum of each file
  {"kind": "rows", "file": "..."}                                             number of rows of a csv or parquet file
  {"kind": "value", "value": ...}                                             a value given by the step itself (for example a tool version)
  {"kind": "bytes", "glob": "data/raw/*/*/annotations/*/*.json"}              number and total size in bytes of the files matching a pattern
  {"kind": "table", "file": "...", "columns": [...], "sort_by": [...]}        rows, columns and sha256 of the table written as csv (parquet bytes differ between library versions)
  {"kind": "npz_sample", "file": "...", "column": "event_id", "where": {...}, "dir": "data/facedyn/frames", "every": 95, "arrays": ["body", "face"]}
                                                                               sha256 of the named arrays of the npz file of every 95th identifier (sorted)
  {"kind": "json_fields", "glob": "models/facedyn/*/train_log.json", "fields": ["n_train", "n_val", "args.rung"]}   chosen fields of every JSON file that matches
  {"kind": "rows_glob", "glob": "pipeline/results/vl2/*/letter.csv", "column": "event_id"}   rows and number of distinct moments of every table that matches
  {"kind": "versions", "packages": ["opencv-python"], "commands": ["ffmpeg"]} versions of the python packages and the first line of `<command> -version`
Optional keys: "ordered": true for `ids` (keep the order of the file instead of sorting); "fallback": {"<path>": "<other path>"} for `sha256` (read the other
path when the first does not exist). An entry whose name starts with "optional_" (an optional sub-step such as the audio download) is not compared when
it is missing from the manifest of the reader.
Paths are relative to the project root (SI_ROOT, or the folder that contains steps/). No content of a file is copied into a manifest."""
from __future__ import annotations
import glob, hashlib, json, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("SI_ROOT") or REPO)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def table(p: Path):
    import pandas as pd
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def entry(e: dict) -> dict:
    k = e["kind"]
    if k == "count":
        return {"kind": k, "glob": e["glob"], "n": len(glob.glob(str(ROOT / e["glob"])))}
    if k == "sha256":
        fb = e.get("fallback") or {}
        pick = lambda f: ROOT / f if (ROOT / f).exists() else ROOT / fb.get(f, f)
        return {"kind": k, "files": {f: (sha256(pick(f)) if pick(f).exists() else "missing") for f in e["files"]}}
    if k == "rows":
        return {"kind": k, "file": e["file"], "n": int(len(table(ROOT / e["file"])))}
    if k == "ids":
        d = table(ROOT / e["file"])
        for c, v in (e.get("where") or {}).items():
            d = d[d[c] == v]
        ids = [str(x) for x in d[e["column"]].tolist()]
        ids = ids if e.get("ordered") else sorted(ids)
        return {"kind": k, "file": e["file"], "column": e["column"], "where": e.get("where"), "n": len(ids), "n_distinct": len(set(ids)), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    if k == "value":
        return {"kind": k, "value": e["value"]}
    if k == "bytes":
        fs = glob.glob(str(ROOT / e["glob"]))
        return {"kind": k, "glob": e["glob"], "n": len(fs), "bytes": sum(os.path.getsize(f) for f in fs)}
    if k == "table":
        d = table(ROOT / e["file"])
        d = d[e["columns"]] if e.get("columns") else d
        d = d.sort_values(e["sort_by"], kind="stable") if e.get("sort_by") else d
        return {"kind": k, "file": e["file"], "n": int(len(d)), "columns": list(d.columns), "sha256": hashlib.sha256(d.to_csv(index=False, lineterminator="\n").encode()).hexdigest()}
    if k == "npz_sample":
        import numpy as np
        d = table(ROOT / e["file"])
        for c, v in (e.get("where") or {}).items():
            d = d[d[c] == v]
        ids = sorted(str(x) for x in d[e["column"]].tolist())[:: e["every"]]
        out = {}
        for i in ids:
            z = np.load(ROOT / e["dir"] / f"{i}.npz") if (ROOT / e["dir"] / f"{i}.npz").exists() else None
            out[i] = {a: (hashlib.sha256(np.ascontiguousarray(z[a]).tobytes()).hexdigest() + ":" + "x".join(map(str, z[a].shape)) + ":" + str(z[a].dtype)) if z is not None else "missing" for a in e["arrays"]}
        return {"kind": k, "dir": e["dir"], "every": e["every"], "n": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "arrays": out}
    if k == "versions":
        import importlib.metadata as im
        v = {"python": sys.version.split()[0]}
        for p in e.get("packages", []):
            try: v[p] = im.version(p)
            except im.PackageNotFoundError: v[p] = "not installed"
        for c in e.get("commands", []):
            try: v[c] = subprocess.run([c, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
            except (OSError, IndexError): v[c] = "not found"
        if e.get("cv2_backend"):
            try:
                import cv2
                v["cv2_backend"] = [l.strip() for l in cv2.getBuildInformation().splitlines() if "avcodec" in l or "avformat" in l]
            except ImportError: v["cv2_backend"] = "not installed"
        return {"kind": k, "value": v}
    if k == "json_fields":
        out = {}
        for f in sorted(glob.glob(str(ROOT / e["glob"]))):
            d = json.load(open(f))
            row = {}
            for fld in e["fields"]:
                v = d
                for part in fld.split("."):
                    v = v.get(part) if isinstance(v, dict) else None
                row[fld] = v
            out[os.path.relpath(f, ROOT)] = row
        return {"kind": k, "glob": e["glob"], "n": len(out), "values": out}
    if k == "rows_glob":
        out = {}
        for f in sorted(glob.glob(str(ROOT / e["glob"]))):
            d = table(Path(f))
            out[os.path.relpath(f, ROOT)] = {"rows": int(len(d)), "moments": int(d[e["column"]].nunique()) if e.get("column") in d.columns else None}
        return {"kind": k, "glob": e["glob"], "n": len(out), "files": out}
    raise SystemExit(f"unknown kind {k}")


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("write", "check"):
        print(__doc__)
        return 2
    step = sys.argv[2]
    out = Path(os.environ.get("SI_MANIFESTS") or ROOT / "manifests_out") / f"{step}.json"      # manifests of a run live below the project root of that run
    if sys.argv[1] == "write":
        spec = {}
        for f in sys.argv[3:]:
            spec.update(json.load(open(f)))
        out.parent.mkdir(parents=True, exist_ok=True)
        def entry_or_missing(e: dict) -> dict:      # a part that was not run (for example OmniHead) leaves its table missing: the entry says so, and the check lists it as different
            try:
                return entry(e)
            except FileNotFoundError as x:
                return {"kind": e["kind"], "missing": os.path.relpath(x.filename, ROOT) if x.filename else "a file"}
        out.write_text(json.dumps({n: entry_or_missing(e) for n, e in spec.items()}, indent=1, sort_keys=True) + "\n")
        print("manifest written:", out)
        return 0
    exp = REPO / "expected" / f"{step}.json"
    if not out.exists() or not exp.exists():
        print("missing:", [str(p) for p in (out, exp) if not p.exists()])
        return 1
    a, b = json.load(open(out)), json.load(open(exp))
    bad = 0
    for n in sorted(set(a) | set(b)):
        if n not in a and n.startswith("optional_"):
            continue
        ea, eb = a.get(n), b.get(n)
        ea, eb = (ea if isinstance(ea, dict) else {}), (eb if isinstance(eb, dict) else {})
        per = next((k for k in ("values", "files") if isinstance(ea.get(k), dict) and isinstance(eb.get(k), dict) and ea.get("kind") in ("json_fields", "rows_glob")), None)
        if per:      # one entry per run: the runs that exist on both sides are compared one by one; runs that only one side has are listed
            common = sorted(set(ea[per]) & set(eb[per]))
            d = [f for f in common if ea[per][f] != eb[per][f]]
            print(f"{n}: {len(common)} runs on both sides, {len(common) - len(d)} equal, {len(d)} different; only here: {len(set(ea[per]) - set(eb[per]))}; only in the author's runs: {len(set(eb[per]) - set(ea[per]))}")
            for f in d:
                print(f"DIFFERENT  {f}\n   here:     {json.dumps(ea[per][f], sort_keys=True)}\n   expected: {json.dumps(eb[per][f], sort_keys=True)}")
            bad += bool(d)
            continue
        if a.get(n) != b.get(n):
            bad += 1
            print(f"DIFFERENT  {n}\n   here:     {json.dumps(a.get(n), sort_keys=True)}\n   expected: {json.dumps(b.get(n), sort_keys=True)}")
    print(f"{step}: {len(set(a) | set(b)) - bad} entries equal, {bad} different")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
