#!/usr/bin/env python3
"""S0.1 Manifest audit: core eligibility with per-event exclusion reasons.
Reads the frozen moment table and the omni-media status files; writes
manifests/core_events.parquet (all events + `core`, `exclude_reasons`, `canon_dur`)
and manifests/audit_report.json. Nothing is rebuilt; this only derives eligibility.
Rules (proposal §03): interval spans only (point/repaired flagged out), 0 < duration <= --max-dur,
inside the video, not clipped, 3P-IS and 3P-V present, no missing target/partner stream,
known voice-activity state, solo and dyad clips present with status ok."""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import pandas as pd
from si_root import ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--max-dur", type=float, default=25.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    man = a.root / "pipeline" / "manifests"
    mt = pd.read_parquet(man / "moment_table.parquet")
    if a.limit:
        mt = mt.head(a.limit)
    status = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(man / "omni_media_status_*.csv")))])
    status = dict(zip(status.event_id, status.status))
    media = a.root / "data" / "omni_media"
    def nonempty(t) -> bool:
        return isinstance(t, str) and t.strip() != ""
    def exists(p: Path) -> bool:
        return p.exists() and p.stat().st_size > 0
    reasons, durs = [], []
    for r in mt.itertuples(index=False):
        rs = []
        dur = float(r.canon_end - r.canon_start)
        durs.append(dur)
        if r.span_kind != "interval":
            rs.append(f"span:{r.span_kind}")
        if dur <= 0:
            rs.append("dur:nonpositive")
        elif dur > a.max_dur:
            rs.append(f"dur:gt{int(a.max_dur)}")
        if r.canon_start < 0 or r.canon_end > r.video_duration_s:
            rs.append("bounds")
        flags = r.qa_flags if isinstance(r.qa_flags, str) else ""
        if "clipped" in flags:
            rs.append("qa:clipped")
        if not nonempty(r.text_3p_is):
            rs.append("text:3p_is_empty")
        if not nonempty(r.text_3p_v):
            rs.append("text:3p_v_empty")
        if nonempty(r.target_streams_missing):
            rs.append("target_stream_missing")
        if nonempty(r.partner_streams_missing):
            rs.append("partner_stream_missing")
        if not isinstance(r.vad_state, str):
            rs.append("vad:unknown")
        st = status.get(r.event_id, "no_status")
        if st != "ok":
            rs.append(f"media:{st}")
        if not exists(media / "solo" / f"{r.event_id}.mp4"):
            rs.append("media:solo_missing")
        if not exists(media / "dyad" / f"{r.event_id}.mp4"):
            rs.append("media:dyad_missing")
        reasons.append(";".join(rs))
    mt = mt.assign(canon_dur=durs, exclude_reasons=reasons, core=[r == "" for r in reasons])
    mt.to_parquet(man / "core_events.parquet", index=False)
    core = mt[mt.core]
    # ---- report
    rep: dict = {}
    rep["events_total"] = int(len(mt))
    rep["events_core"] = int(len(core))
    rep["explanation_4974_vs_4971"] = {
        "unique_3p_is_spans": int(mt.n_3p_is.gt(0).sum()),
        "events_with_3p_v_only": int((mt.n_3p_is == 0).sum()),
        "events_with_3p_is_but_no_3p_v": int(((mt.n_3p_is > 0) & (mt.n_3p_v == 0)).sum()),
    }
    reason_counts: dict = {}
    for rs in reasons:
        for x in filter(None, rs.split(";")):
            reason_counts[x] = reason_counts.get(x, 0) + 1
    rep["exclusion_reason_counts"] = dict(sorted(reason_counts.items(), key=lambda kv: -kv[1]))
    rep["excluded_events"] = int((~mt.core).sum())
    rep["core_by_condition_vendor"] = pd.crosstab(core.condition, core.vendor).to_dict()
    rep["core_components_by_condition"] = core.groupby("condition").component_id.nunique().to_dict()
    rep["core_participants_by_condition"] = core.groupby("condition").target_key.nunique().to_dict()
    cs = core.component_id.value_counts(normalize=True)
    rep["core_largest_component_share"] = float(cs.iloc[0])
    rep["core_top3_component_share"] = float(cs.iloc[:3].sum())
    rep["core_paired_1p3p"] = int(core.paired_1p_3p.sum())
    rep["core_vad_by_condition"] = pd.crosstab(core.condition, core.vad_state).to_dict()
    rep["core_overlap_flag_kept"] = int(core.qa_flags.fillna("").str.contains("overlap").sum())
    rep["core_canon_dur"] = {"median": float(core.canon_dur.median()), "p90": float(core.canon_dur.quantile(.9)),
                             "max": float(core.canon_dur.max())}
    (man / "audit_report.json").write_text(json.dumps(rep, indent=1))
    print("=== S0.1 manifest audit ===")
    print(f"events total {rep['events_total']}  core {rep['events_core']}  excluded {rep['excluded_events']}")
    print("4974 = 4971 unique 3P-IS spans + 3 events with 3P-V only ->", rep["explanation_4974_vs_4971"])
    print("\nexclusion reasons (an event may carry several):")
    for k, v in rep["exclusion_reason_counts"].items():
        print(f"  {k:28s} {v}")
    print("\ncore by condition x vendor:\n", pd.crosstab(core.condition, core.vendor))
    print("\ncore components / participants by condition:", rep["core_components_by_condition"], rep["core_participants_by_condition"])
    print(f"largest component share {rep['core_largest_component_share']:.3f}  top3 {rep['core_top3_component_share']:.3f}")
    print("core paired 1P/3P:", rep["core_paired_1p3p"], " overlap-flagged kept:", rep["core_overlap_flag_kept"])
    print("\ncore vad_state by condition:\n", pd.crosstab(core.condition, core.vad_state))
    print("core canon duration:", rep["core_canon_dur"])
    print("\nwrote", man / "core_events.parquet", "and audit_report.json")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
