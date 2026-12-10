#!/usr/bin/env python3
"""Stage 1 of SI-Moments: build the moment table (proposal section 5).

One row per event = one (file_id, span) with every annotation text present.
Implements the deterministic span-QA rules:

  1. zero-duration rows -> point events, canonical window +-1.5 s, flag `point`
  2. reversed rows -> swapped when the swapped interval lies inside the video
     and overlaps the 3P-V span for the same moment; else flag `invalid`
  3. spans extending past the video are clipped, flag `clipped`
  4. several texts on one (file_id, start_ts, end_ts) form ONE event
  5. 1P and 3P rows at identical timestamps join into one event (655 expected)
  6. exact duplicate rows dropped; overlapping spans kept, flag `overlap`

Identity: participants keyed as V##_P#### (vendor-qualified, zero-padded).

Inputs
  --raw       root of downloaded streams ({label}/{split}/annotations/...)
  --assets    official assets dir (filelist.csv, interactions.csv, ...)
  --acq       acquisition manifest (2,150 rows)
  --durations optional CSV file_id,duration_s from ffprobe (else VAD max end)
Outputs
  <out>/moment_table.parquet + .csv, <out>/moment_table_report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANN_TYPES = ["3P-IS", "3P-R", "3P-V", "1P-IS", "1P-R"]
POINT_HALF_WINDOW = 1.5  # half the 3P median span (3 s)

FILE_ID_RE = re.compile(r"^V(\d+)_S(\d+)_I(\d+)_P(\w+)$")


def vq_key(file_id: str) -> str:
    """Vendor-qualified participant key V##_P#### with zero-padding."""
    m = FILE_ID_RE.match(file_id)
    v, p = m.group(1), m.group(4)
    if p[-1:].isalpha():
        core, suf = p[:-1], p[-1]
    else:
        core, suf = p, ""
    return f"V{int(v):02d}_P{int(core):04d}{suf}"


def interaction_key(fid: str) -> str:
    return fid.rsplit("_P", 1)[0]


def interaction_id(fid: str) -> str:
    return fid.split("_I", 1)[1].split("_P", 1)[0]


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_annotation_rows(raw: Path) -> list[dict]:
    """Every annotation row with file_id, type, row order, start, end, text."""
    rows = []
    for p in sorted(raw.glob("*/*/annotations/*/*.json")):
        atype = p.parent.name
        fid = p.stem
        label, split = p.parts[-5], p.parts[-4]
        for order, rec in enumerate(load_jsonl(p)):
            rows.append({
                "file_id": fid, "label": label, "split": split,
                "ann_type": atype, "row_order": order,
                "start_ts": float(rec["start_ts"]),
                "end_ts": float(rec["end_ts"]),
                "text": (rec.get("annotation") or "").strip(),
            })
    return rows


_vad_cache: dict[Path, list[tuple[float, float]]] = {}


def parse_vad(path: Path) -> list[tuple[float, float]]:
    """Return voiced (start, end) segments; tolerant to schema variants."""
    if path in _vad_cache:
        return _vad_cache[path]
    segs: list = []
    if path.exists():
        for rec in load_jsonl(path):
            if isinstance(rec, list):
                segs.extend(_vad_seg(seg) for seg in rec)
            else:
                segs.append(_vad_seg(rec))
    result = [s for s in segs if s is not None]
    _vad_cache[path] = result
    return result


def _vad_seg(rec) -> tuple[float, float] | None:
    if isinstance(rec, (list, tuple)) and len(rec) == 2:
        return float(rec[0]), float(rec[1])
    if isinstance(rec, dict):
        for a, b in (("start", "end"), ("start_ts", "end_ts"),
                     ("start_time", "end_time"), ("begin", "end")):
            if a in rec and b in rec:
                return float(rec[a]), float(rec[b])
    return None


def voiced_fraction(segs: list[tuple[float, float]], w0: float, w1: float) -> float:
    if w1 <= w0 or not segs:
        return 0.0
    tot = sum(max(0.0, min(e, w1) - max(s, w0)) for s, e in segs)
    return tot / (w1 - w0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--acq", type=Path, required=True)
    ap.add_argument("--durations", type=Path, default=None)
    ap.add_argument("--stream-status", type=Path, default=None,
                    help="stream_status.csv -> per-event availability columns")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vad-threshold", type=float, default=0.1,
                    help="voiced fraction above which a person counts as speaking")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ---------- assets ----------
    filelist = {r["file_id"]: r
                for r in csv.DictReader((args.assets / "filelist.csv").open())}
    acq = list(csv.DictReader(args.acq.open()))
    by_ikey: dict[str, list[str]] = defaultdict(list)
    for r in acq:
        by_ikey[r["interaction_key"]].append(r["file_id"])

    interactions = {r["prompt_hash"]: r for r in
                    csv.DictReader((args.assets / "interactions.csv").open())}
    inter_by_id: dict[str, dict] = {}
    for r in interactions.values():
        for key in ("interaction_id", "prompt_id_unique"):
            if r.get(key):
                inter_by_id[str(r[key]).lstrip("0") or "0"] = r

    rel_map = {}
    for r in csv.DictReader((args.assets / "relationships.csv").open()):
        v = r["vendor_id"] if r["vendor_id"].startswith("V") else f"V{int(r['vendor_id']):02d}"
        rel_map[(v, str(int(r["session_id"])))] = r

    durations: dict[str, float] = {}
    if args.durations and args.durations.exists():
        for r in csv.DictReader(args.durations.open()):
            durations[r["file_id"]] = float(r["duration_s"])

    bad_streams: dict[str, list[str]] = defaultdict(list)
    if args.stream_status and args.stream_status.exists():
        for r in csv.DictReader(args.stream_status.open()):
            if r["status"] != "ok":
                bad_streams[r["file_id"]].append(f"{r['stream']}:{r['status']}")

    # ---------- annotation rows ----------
    rows = load_annotation_rows(args.raw)
    report["rows_retrieved"] = dict(Counter(r["ann_type"] for r in rows))

    # rule 6a: exact duplicates (file, type, start, end, text)
    seen = set()
    uniq, n_dup = [], 0
    for r in rows:
        k = (r["file_id"], r["ann_type"], r["start_ts"], r["end_ts"], r["text"])
        if k in seen:
            n_dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    rows = uniq
    report["exact_duplicate_rows_dropped"] = n_dup

    # 3P-V spans per file (for reversed repair), normalized to (min, max)
    # because the sibling 3P-V row of a reversed moment is typically reversed
    # in the same way.
    v_spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        if r["ann_type"] == "3P-V" and r["end_ts"] != r["start_ts"]:
            lo, hi = sorted((r["start_ts"], r["end_ts"]))
            v_spans[r["file_id"]].append((lo, hi))

    # duration fallback: VAD max end
    def file_duration(fid: str, label: str, split: str) -> float | None:
        if fid in durations:
            return durations[fid]
        vad_path = args.raw / label / split / "metadata" / "vad" / f"{fid}.jsonl"
        segs = parse_vad(vad_path)
        return max((e for _, e in segs), default=None)

    dur_cache: dict[str, float | None] = {}

    # rule 2: reversed spans
    n_rev = n_rev_repaired = n_rev_invalid = 0
    for r in rows:
        r["span_flags"] = []
        if r["end_ts"] < r["start_ts"]:
            n_rev += 1
            s, e = r["end_ts"], r["start_ts"]  # swapped
            if r["file_id"] not in dur_cache:
                dur_cache[r["file_id"]] = file_duration(r["file_id"], r["label"], r["split"])
            dur = dur_cache[r["file_id"]]
            inside = s >= 0 and (dur is None or e <= dur + 0.5)
            overlaps_v = any(not (e <= vs or s >= ve)
                             for vs, ve in v_spans.get(r["file_id"], []))
            if inside and overlaps_v:
                r["start_ts"], r["end_ts"] = s, e
                r["span_flags"].append("repaired")
                n_rev_repaired += 1
            else:
                r["span_flags"].append("invalid")
                n_rev_invalid += 1
    report["reversed_rows"] = {"total": n_rev, "repaired": n_rev_repaired,
                               "invalid": n_rev_invalid}

    # ---------- rules 4+5: group rows into events ----------
    events: dict[tuple, dict] = {}
    for r in rows:
        if "invalid" in r["span_flags"]:
            key = (r["file_id"], r["start_ts"], r["end_ts"], "invalid")
        else:
            key = (r["file_id"], r["start_ts"], r["end_ts"])
        ev = events.setdefault(key, {
            "file_id": r["file_id"], "label": r["label"], "split": r["split"],
            "start_ts": r["start_ts"], "end_ts": r["end_ts"],
            "texts": defaultdict(list), "flags": set(),
        })
        ev["texts"][r["ann_type"]].append((r["row_order"], r["text"]))
        ev["flags"].update(r["span_flags"])

    report["events_total"] = len(events)
    report["events_paired_1p3p"] = sum(
        1 for ev in events.values()
        if ev["texts"].get("1P-IS") and ev["texts"].get("3P-IS"))

    # ---------- canonical windows + remaining QA ----------
    out_rows = []
    span_lengths_3p, span_lengths_1p = [], []
    by_file_events: dict[str, list[tuple[float, float, str]]] = defaultdict(list)

    for key, ev in sorted(events.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        fid = ev["file_id"]
        s, e = ev["start_ts"], ev["end_ts"]
        flags = set(ev["flags"])

        if fid not in dur_cache:
            dur_cache[fid] = file_duration(fid, ev["label"], ev["split"])
        dur = dur_cache[fid]

        if "invalid" in flags:
            span_kind = "invalid"
            c0 = c1 = None
        elif e == s:
            span_kind = "point"
            flags.add("point")
            c0, c1 = s - POINT_HALF_WINDOW, s + POINT_HALF_WINDOW
        else:
            span_kind = "repaired" if "repaired" in flags else "interval"
            c0, c1 = s, e

        if c0 is not None:
            if c0 < 0:
                c0 = 0.0
                flags.add("clipped")
            if dur is not None and c1 > dur:
                c1 = dur
                flags.add("clipped")

        # partner lookup
        partners = [f for f in by_ikey.get(interaction_key(fid), []) if f != fid]
        partner = partners[0] if partners else None

        frow = filelist.get(fid, {})
        iid = interaction_id(fid).lstrip("0") or "0"
        prompt = inter_by_id.get(iid)
        m = FILE_ID_RE.match(fid)
        vendor = f"V{int(m.group(1)):02d}"
        session = m.group(2)
        rel = rel_map.get((vendor, str(int(session))))

        texts = {t: [txt for _, txt in sorted(ev["texts"].get(t, []))]
                 for t in ANN_TYPES}
        # span-length stats over raw positive-duration spans (matches the
        # proposal's section-3 table: a paired event counts in both streams)
        if span_kind == "interval":
            if texts["3P-IS"]:
                span_lengths_3p.append(e - s)
            if texts["1P-IS"]:
                span_lengths_1p.append(e - s)

        event_id = f"{fid}_{s:.3f}_{e:.3f}"
        if c0 is not None:
            by_file_events[fid].append((c0, c1, event_id))

        out_rows.append({
            "event_id": event_id,
            "target_file_id": fid,
            "partner_file_id": partner,
            "vendor": vendor,
            "session": session,
            "interaction_key": interaction_key(fid),
            "prompt_hash": prompt.get("prompt_hash") if prompt else None,
            "interaction_type": prompt.get("interaction_type") if prompt else None,
            "prompt_octant_a": (prompt.get("ipc_a") or None) if prompt else None,
            "prompt_octant_b": (prompt.get("ipc_b") or None) if prompt else None,
            "condition": ev["label"],
            "official_split": ev["split"],
            "target_key": vq_key(fid),
            "partner_key": vq_key(partner) if partner else None,
            "start_ts": s, "end_ts": e,
            "canon_start": c0, "canon_end": c1,
            "span_kind": span_kind,
            "video_duration_s": dur,
            "n_3p_is": len(texts["3P-IS"]), "n_3p_r": len(texts["3P-R"]),
            "n_3p_v": len(texts["3P-V"]), "n_1p_is": len(texts["1P-IS"]),
            "n_1p_r": len(texts["1P-R"]),
            "text_3p_is": " ||| ".join(texts["3P-IS"]) or None,
            "text_3p_r": " ||| ".join(texts["3P-R"]) or None,
            "text_3p_v": " ||| ".join(texts["3P-V"]) or None,
            "text_1p_is": " ||| ".join(texts["1P-IS"]) or None,
            "text_1p_r": " ||| ".join(texts["1P-R"]) or None,
            "relationship": (rel or {}).get("relationship"),
            "qa_flags": ",".join(sorted(flags)) or None,
            "paired_1p_3p": bool(texts["1P-IS"] and texts["3P-IS"]),
            "target_streams_missing": ",".join(sorted(bad_streams[fid])) or None,
            "partner_streams_missing": (",".join(sorted(bad_streams[partner]))
                                        or None) if partner else None,
        })

    # rule 6b: overlap flag
    row_by_id = {r["event_id"]: r for r in out_rows}

    def add_flag(event_id: str, flag: str) -> None:
        row = row_by_id[event_id]
        flags = set(row["qa_flags"].split(",")) if row["qa_flags"] else set()
        flags.add(flag)
        row["qa_flags"] = ",".join(sorted(flags))

    n_overlap = 0
    for fid, lst in by_file_events.items():
        lst.sort()
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[j][0] >= lst[i][1]:
                    break
                add_flag(lst[i][2], "overlap")
                add_flag(lst[j][2], "overlap")
                n_overlap += 1
    report["overlapping_event_pairs"] = n_overlap

    # ---------- VAD states ----------
    n_vad_ok = 0
    for row in out_rows:
        if row["canon_start"] is None:
            row["target_voiced_frac"] = row["partner_voiced_frac"] = None
            row["vad_state"] = None
            continue
        t_segs = parse_vad(args.raw / row["condition"] / row["official_split"]
                           / "metadata" / "vad" / f"{row['target_file_id']}.jsonl")
        p_segs = parse_vad(args.raw / row["condition"] / row["official_split"]
                           / "metadata" / "vad" / f"{row['partner_file_id']}.jsonl") \
            if row["partner_file_id"] else []
        tf = voiced_fraction(t_segs, row["canon_start"], row["canon_end"])
        pf = voiced_fraction(p_segs, row["canon_start"], row["canon_end"])
        row["target_voiced_frac"] = round(tf, 4) if t_segs else None
        row["partner_voiced_frac"] = round(pf, 4) if p_segs else None
        if not t_segs or not p_segs:
            # a VAD stream empty at source is unknown, not silence
            row["vad_state"] = None
            continue
        th = args.vad_threshold
        t_on, p_on = tf >= th, pf >= th
        row["vad_state"] = ("both" if t_on and p_on else
                            "speaking" if t_on else
                            "listening" if p_on else "neither")
        n_vad_ok += 1
    report["events_with_target_vad"] = n_vad_ok

    # ---------- stats + write ----------
    report["unique_spans"] = {
        "3P-IS": sum(1 for r in out_rows if r["n_3p_is"]),
        "1P-IS": sum(1 for r in out_rows if r["n_1p_is"])}
    report["zero_duration_spans"] = {
        "3P": sum(1 for r in out_rows if r["span_kind"] == "point" and r["n_3p_is"]),
        "1P": sum(1 for r in out_rows if r["span_kind"] == "point" and r["n_1p_is"])}
    report["positive_duration_spans"] = {
        "3P": len(span_lengths_3p), "1P": len(span_lengths_1p)}
    report["median_span_s"] = {
        "3P": round(statistics.median(span_lengths_3p), 2) if span_lengths_3p else None,
        "1P": round(statistics.median(span_lengths_1p), 2) if span_lengths_1p else None}
    report["span_kind_counts"] = dict(Counter(r["span_kind"] for r in out_rows))
    report["vad_state_counts"] = dict(Counter(r["vad_state"] for r in out_rows
                                              if r["vad_state"]))

    import pandas as pd
    df = pd.DataFrame(out_rows)
    df.to_parquet(args.out / "moment_table.parquet", index=False)
    df.to_csv(args.out / "moment_table.csv", index=False)
    (args.out / "moment_table_report.json").write_text(
        json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))
    print(f"\nwrote {len(df)} events -> {args.out}/moment_table.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
