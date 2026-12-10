#!/usr/bin/env python3
from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import os

ROOT = Path(os.environ.get("SI_ROOT") or Path(__file__).resolve().parents[2])


R = (ROOT / "pipeline"); OUT = R / "paper/ijcv"
N: dict[str, str] = {}

def put(key: str, val, kind: str = "acc") -> None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        N[key] = "n/a"; return
    if kind == "int": N[key] = f"{int(val):,}".replace(",", "{,}")
    elif kind == "acc": N[key] = f"{val:.3f}"
    elif kind == "delta": N[key] = f"{val:+.3f}"
    elif kind == "pct": N[key] = f"{100 * val:.1f}"
    elif kind == "p": N[key] = "<0.001" if val < 0.001 else f"{val:.3f}"
    elif kind == "f1": N[key] = f"{val:.1f}"
    elif kind == "f2": N[key] = f"{val:.2f}"
    else: N[key] = str(val)

def J(p): return json.load(open(R / p))

# ---------------------------------------------------------------- dataset
# Values that need the prepared dataset (manifests with observers' notes and transcripts, frames): computed when the prepared data are
# present; otherwise the values of the author's run are read from manifests/paper_aggregates.json (statements under `if _HAVE_DATA:`).
_HAVE_DATA = (R / "manifests/facedyn_data.parquet").exists()
if not _HAVE_DATA: N.update(json.load(open(R / "manifests/paper_aggregates.json")))
if _HAVE_DATA:
    mt = pd.read_parquet(R / "manifests/moment_table.parquet"); rep = J("manifests/moment_table_report.json")
if _HAVE_DATA:
    put("data.events", rep["events_total"], "int"); put("data.paired", rep["events_paired_1p3p"], "int")
if _HAVE_DATA:
    put("data.median_span_3p", rep["median_span_s"]["3P"], "f1"); put("data.median_span_1p", rep["median_span_s"]["1P"], "f1")
if _HAVE_DATA:
    put("data.interactions", mt.interaction_key.nunique(), "int"); put("data.target_videos", mt.target_file_id.nunique(), "int")
if _HAVE_DATA:
    put("data.targets", mt.target_key.nunique(), "int"); put("data.people", len(set(mt.target_key) | set(mt.partner_key)), "int")
if _HAVE_DATA:
    put("data.sessions", mt.session.nunique(), "int"); put("data.components", mt.component_id.nunique(), "int")
if _HAVE_DATA:
    cs = mt.component_id.value_counts(normalize=True); put("data.largest_component_pct", cs.iloc[0], "pct"); put("data.top3_component_pct", cs.iloc[:3].sum(), "pct")
if _HAVE_DATA:
    dur = pd.read_csv(R / "manifests/durations.csv"); acq = pd.read_csv(R / "manifests/acquisition_filelist.csv")
if _HAVE_DATA:
    put("data.files", len(acq), "int"); put("data.hours", dur.duration_s.sum() / 3600, "f1"); put("data.median_recording_s", dur.duration_s.median(), "int")
aud = J("manifests/audit_report.json"); put("core.events", aud["events_core"], "int"); put("core.excluded", aud["excluded_events"], "int"); put("core.paired", aud["core_paired_1p3p"], "int")
for c in ("improvised", "naturalistic"):
    put(f"core.events.{c}", sum(aud["core_by_condition_vendor"][v][c] for v in ("V00", "V03")), "int")
    for v in ("V00", "V03"): put(f"core.events.{c}.{v}", aud["core_by_condition_vendor"][v][c], "int")
    for s in ("both", "listening", "speaking", "neither"): put(f"core.vad.{c}.{s}", aud["core_vad_by_condition"][s][c], "int")
pr = J("manifests/partition_report.json")
for s in ("dev_core", "test_core", "panel500", "panel100", "dev150"):
    for k in ("events", "components", "participants", "paired"): put(f"part.{s}.{k}", pr[s][k], "int")
    for c in ("improvised", "naturalistic"): put(f"part.{s}.{c}", pr[s]["by_condition"][c], "int")

# ---------------------------------------------------------------- parser and grounding
if _HAVE_DATA:
    cm = pd.read_parquet(R / "manifests/cues_3pv.parquet"); llm = [c for c in cm if c.startswith("llm_")]
if _HAVE_DATA:
    put("parser.cues_per_text", cm[llm].sum(1)[cm.parse_ok].mean(), "f2"); put("parser.n_cues", len(llm), "int")

# ---------------------------------------------------------------- model runs (E1) for each available model
def model_block(prefix: str, mdir: str, tag: str) -> None:
    for sub in ("panel500", "test"):
        f = R / f"results/{mdir}/{tag}/analysis_{sub}.json"
        if not f.exists(): continue
        a = json.load(open(f))
        for r in a.get("t2_accuracy", []):
            b = f"{prefix}.{sub}.{r['cond']}"
            put(b + ".acc", r["acc"]); put(b + ".lo", r["ci_lo"]); put(b + ".hi", r["ci_hi"]); put(b + ".n", r["n"], "int")
            for k in ("improvised", "naturalistic", "listening", "speaking"): put(f"{b}.{k}", r[k])
        for r in a.get("t2_family", []):
            b = f"{prefix}.{sub}.fam.{r['contrast']}"
            put(b + ".d", r["delta"], "delta"); put(b + ".lo", r["ci_lo"], "delta"); put(b + ".hi", r["ci_hi"], "delta"); put(b + ".p", r["p_perm"], "p"); put(b + ".pholm", r["p_holm"], "p")
            put(b + ".dl", r["delta_listening"], "delta"); put(b + ".dllo", r["list_lo"], "delta"); put(b + ".dlhi", r["list_hi"], "delta")
        for r in a.get("t1", []):
            b = f"{prefix}.{sub}.t1.{r['cue']}.{r['condition']}"
            put(b + ".n", r.get("n_pos"), "int"); put(b + ".ncomp", r.get("n_comp_pos"), "int"); put(b + ".supported", "yes" if r.get("supported") else "no", "str")
            put(b + ".perceived", {True: "yes", False: "no", None: "--"}[r.get("perceived")], "str")
            for k in ("V", "V_lo", "V_hi", "C1", "C0", "SHUF", "C4", "C3"): put(f"{b}.{k}", r.get(k, np.nan))
model_block("m1", "omni", "e1_test"); model_block("m2", "ming", "e1_test")
# further analyses of the frozen-model study: face close-up, region masking, third model (cue perception), and the state-reading additions

# ---------------------------------------------------------------- text baselines, T3

# clip sizes are pipeline constants (make_omni_media.py, make_face_media.py), verified by check_media.py
# ---------------------------------------------------------------- FaceDyn (method): data, face track, LoRA search, ladder scores
if _HAVE_DATA:
    fd = pd.read_parquet(R / "manifests/facedyn_data.parquet"); fdf = fd[fd.has_frames]
if _HAVE_DATA:
    put("fd.data.events", len(fd), "int"); put("fd.data.with_frames", len(fdf), "int"); put("fd.data.no_frames", len(fd) - len(fdf), "int")
if _HAVE_DATA:
    put("fd.data.instructions", fd.instruction.nunique(), "int")
if _HAVE_DATA:
    for col in ("behaviour", "state", "transcript"):
        w = fdf[col].fillna("").str.split().str.len(); put(f"fd.words.{col}.median", w.median(), "int"); put(f"fd.words.{col}.mean", w.mean(), "f1")
# fixed split of the method experiments (fixed on 18 Nov 2026): test = fold 0, development = folds 1-4 (training + validation by whole components)
if _HAVE_DATA:
    _pt = pd.read_parquet(R / "manifests/partition.parquet").set_index("event_id"); _te = fdf[fdf.fold == 0]; _dv = fdf[fdf.fold != 0]
if _HAVE_DATA:
    put("fd.test.events", len(_te), "int"); put("fd.test.components", _te.component_id.nunique(), "int"); put("fd.test.pct", len(_te) / len(fdf), "pct")
if _HAVE_DATA:
    put("fd.test.improvised", int((_te.condition == "improvised").sum()), "int"); put("fd.test.naturalistic", int((_te.condition == "naturalistic").sum()), "int")
if _HAVE_DATA:
    put("fd.dev.events", len(_dv), "int"); put("fd.dev.components", _dv.component_id.nunique(), "int")
if _HAVE_DATA:
    ft = pd.read_csv(str(ROOT / "data/facedyn/face_track_status_core.csv")); fok = ft[ft.status.isin(["ok", "cached"])]; put("fd.track.no_face", int((ft.status == "no_face").sum()), "int")
if _HAVE_DATA:
    put("fd.track.built", len(fok), "int"); put("fd.track.mean_valid", fok.n_valid.mean(), "f2"); put("fd.track.all_valid_pct", (fok.n_valid == fok.n_valid.max()).mean(), "pct")
# design constants of make_face_track.py / build_facedyn_data.py / eval_vl2.py
for k, v in {"fd.frames": 16, "fd.pre_s": 2, "fd.face_px": 224, "fd.body_w": 203, "fd.body_h": 360, "fd.max_new": 90}.items(): put(k, v, "int")
# further design constants, each with the script that sets it: make_face_track.py (CONF, >= 10 keypoints, 40 px lower limit, 60% of the box inside the crop, 5 + 68 keypoints),
# vl2_core.py (336 px, 256-d face features, 4 x 4 grid), train_vl2.py (3% warm-up, clipping at 1.0, learning rates of the connector and of the face projector), test sizes of the learning curve
for k, v in {"fd.kp_min": 10, "fd.box_min_px": 40, "fd.box_inside_pct": 60, "fd.kp_head": 5, "fd.kp_face": 68, "fd.enc_px": 336, "fd.fx_dim": 256, "fd.fx_grid": 4, "fd.fx_tok_frame": 16, "fd.fx_tok": 256,
             "fd.warmup_pct": 3, "fd.size.e25": 8, "fd.size.e50": 4}.items(): put(k, v, "int")
put("fd.closeup_scale", 2.0, "f1")   # crop_faces.py MARGIN: side of the fixed box of the face close-up, in units of the landmark extent
put("fd.kp_conf", 0.3, "f1"); put("fd.clip", 1.0, "f1"); N["fd.proj_lr"] = lr_s(2e-5) if "lr_s" in globals() else "2\\times10^{-5}"; N["fd.face_proj_lr"] = "1\\times10^{-4}"
put("fd.box_scale", 1.6, "f1")
def lr_s(x: float) -> str:
    m, e = f"{x:.0e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"
HP = {p.parent.name.split("_")[1]: json.load(open(p)) for p in sorted((R.parent / "models/facedyn").glob("hp_*/train_log.json"))}
def epochs(lg: dict) -> dict: return {e["epoch"]: e for e in lg["log"] if "epoch" in e}
for x, lg in HP.items():
    a_ = lg["args"]; put(f"fd.hp.{x}.rank", a_["rank"], "int"); put(f"fd.hp.{x}.alpha", a_["alpha"], "int"); N[f"fd.hp.{x}.lr"] = lr_s(a_["lr"])
    N[f"fd.hp.{x}.proj"] = "frozen" if a_["freeze_projector"] else "trained"; put(f"fd.hp.{x}.dropout", a_["dropout"], "f2"); put(f"fd.hp.{x}.wd", a_["weight_decay"], "f2")
    ep = epochs(lg)
    for e, r in ep.items():
        put(f"fd.hp.{x}.e{e}.train", r["train_loss"]); put(f"fd.hp.{x}.e{e}.hold", r["val_loss"]); put(f"fd.hp.{x}.e{e}.letter", r["val_letter"])
    if ep:
        be = min(ep, key=lambda e: ep[e]["val_loss"]); put(f"fd.hp.{x}.best", ep[be]["val_loss"]); put(f"fd.hp.{x}.best_epoch", be, "int")
if _HAVE_DATA:
    if HP:
        g0 = next(iter(HP.values())); a0 = g0["args"]
        put("fd.hp.runs", len(HP), "int"); put("fd.hp.n_train", g0["n_train"], "int"); put("fd.hp.n_hold", g0["n_val"], "int"); put("fd.hp.val_n", a0["val_n"], "int"); put("fd.hp.letter_n", a0["val_letter"], "int")
        put("fd.hp.epochs", a0["epochs"], "int"); put("fd.hp.batch", a0["bs"] * a0["accum"], "int"); put("fd.hp.start.hold", g0["log"][0]["val_loss"]); put("fd.hp.start.letter", g0["log"][0]["val_letter"])
        done = {x: epochs(lg) for x, lg in HP.items() if len(epochs(lg)) == a0["epochs"]}
        put("fd.hp.best.min", min(min(r["val_loss"] for r in ep.values()) for ep in done.values())); put("fd.hp.best.max", max(min(r["val_loss"] for r in ep.values()) for ep in done.values())); put("fd.hp.e3.min", min(ep[a0["epochs"]]["val_loss"] for ep in done.values())); put("fd.hp.e3.max", max(ep[a0["epochs"]]["val_loss"] for ep in done.values()))
        put("fd.hp.worse_at_e3", sum(ep[a0["epochs"]]["val_loss"] > min(ep[e]["val_loss"] for e in ep if e < a0["epochs"]) for ep in done.values()), "int"); put("fd.hp.completed", len(done), "int")
        bests = sorted(min(r["val_loss"] for r in ep.values()) for ep in done.values()); put("fd.hp.top5.spread", bests[4] - bests[0]); put("fd.hp.top5.max", bests[4])
        # the inner hold-out of the search, recomputed with the code of train_vl2.py (seed 42, whole components, about 20% of the training events)
        tr_ = fdf[fdf.fold != a0["rotation"]]; rng_ = np.random.default_rng(a0["seed"]); comps_ = np.array(sorted(tr_.component_id.unique()))
        rng_.choice(comps_, size=max(1, int(round(len(comps_) * a0["hold_frac"]))), replace=False); size_ = tr_.groupby("component_id").size(); tgt_ = a0["hold_frac"] * len(tr_); hold_, tot_ = set(), 0
        for c_ in rng_.permutation(comps_):
            if tot_ >= tgt_: break
            if tot_ + size_[c_] <= 1.3 * tgt_: hold_.add(c_); tot_ += int(size_[c_])
        assert tot_ == g0["n_val"], (tot_, g0["n_val"])
        put("fd.hp.hold_components", len(hold_), "int"); put("fd.hp.train_components", len(comps_) - len(hold_), "int")
put("fd.lora_params_m", 21.0, "f1")   # trainable adapter parameters in millions at rank 8, as printed by train_vl2.py ("trainable: LoRA 21.0 M")
# second backbone (train_gemma.py): settings and validation loss, read from the training logs
for _t, _nm in (("g31blank_rot0", "gblank"), ("g31body_rot0", "gbody")):
    _p = R.parent / "models/facedyn" / _t / "train_log.json"
    if not _p.exists(): continue
    _lg = json.load(open(_p)); _a = _lg["args"]; _ep = {e["epoch"]: e for e in _lg["log"] if "epoch" in e}; _best = min(_ep, key=lambda k: _ep[k]["val_loss"])
    put(f"g31.{_nm}.best_epoch", _best, "int"); put(f"g31.{_nm}.val0", _lg["log"][0]["val_loss"], "f2"); put(f"g31.{_nm}.hours", _ep[max(_ep)]["seconds"] / 3600, "f1"); put(f"g31.{_nm}.n_train", _lg["n_train"], "int"); put(f"g31.{_nm}.n_val", _lg["n_val"], "int")
    for _k, _e in _ep.items(): put(f"g31.{_nm}.val.ep{_k}", _e["val_loss"])
    if _nm == "gbody":
        put("g31.rank", _a["rank"], "int"); put("g31.alpha", _a["alpha"], "int"); N["g31.dropout"] = str(_a["dropout"]); N["g31.lr"] = lr_s(_a["lr"]); put("g31.epochs", _a["epochs"], "int"); put("g31.accum", _a["accum"], "int"); put("g31.val_n", _a["val_n"], "int"); put("g31.steps", _ep[max(_ep)]["step"], "int")
# first answer token of the Gemma models in the letter question (letter_tokens_gemma.py)
_lt = R / "results/vl2/letter_tokens_gemma.json"
if _lt.exists():
    _LT = json.load(open(_lt)); _nm = {"none": "gbase", "g31blank_rot0_ep2": "gblank", "g31body_rot0_ep2": "gbody", "g31blank_s43_rot0_ep2": "gblanks43", "g31body_s43_rot0_ep2": "gbodys43", "g31body_s44_rot0_ep2": "gbodys44"}
    for _k, _r in _LT.items():
        if _k not in _nm: continue
        put(f"lt.{_nm[_k]}.mass", _r["mass_on_letters"]); put(f"lt.{_nm[_k]}.the", sum(v for t, _, v in _r["top_tokens"] if t.strip() == "The")); put("lt.n_prompts", _r["n_prompts"], "int"); put("lt.n_moments", _r["n_prompts"] // 2, "int")
# ladder scores on the evaluation fold of rotation 0 (score_vl2.py --out score_ladder_rot0.json); short names used in the manuscript
FD_ROWS = {"g31base_rot0_eval": "gbase", "g31baseblank_rot0_eval": "gbaseblank", "g31blank_rot0_eval": "gblank", "g31body_rot0_eval": "gbody", "g31blank_s43_rot0_eval": "gblanks43", "g31blank_s44_rot0_eval": "gblanks44", "g31body_s43_rot0_eval": "gbodys43", "g31body_s44_rot0_eval": "gbodys44",
           "r0_rot0_eval": "r0", "r1blank_rot0_eval": "blank", "r1g_rot0_eval": "r1", "r3g_rot0_eval": "r3", "r1_rot0_eval": "first",
           "r0blank_rot0_eval": "r0blank", "r0_noT_rot0_eval": "r0noT", "r1blank_noT_rot0_eval": "blanknoT", "r1g_noT_rot0_eval": "r1noT", "r1g_s43_rot0_eval": "s43",
           "r2g_rot0_eval": "r2", "r4g_rot0_eval": "r4", "r5g_rot0_eval": "r5", "r6g_rot0_eval": "r6", "r6g_ep2_rot0_eval": "r6e2", "bench_nemo_eval": "bnemo", "bench_gemma_eval": "bgemma", "r1oh_rot0_eval": "r1oh", "r1oh_txtswap_rot0_eval": "r1ohswap", "r1paper_rot0_eval": "paper", "rface_rot0_eval": "rface", "r3e_projT_rot0_eval": "r3t",
           "bench_omni_eval": "bomni", "bench_vl_eval": "bvl", "bench_ming_eval": "bming", "bench_vl32_eval": "bvl32", "bench_vl3_eval": "bvl3",
           "r1blank_s43_rot0_eval": "blanks43", "r1blank_s44_rot0_eval": "blanks44", "r1g_s44_rot0_eval": "s44", "r3g_s43_rot0_eval": "r3s43", "r3g_s44_rot0_eval": "r3s44",
           "r3g_faceswap_rot0_eval": "r3swap", "r3g_faceblank_rot0_eval": "r3fblank",
           "r1g_bodyblank_rot0_eval": "r1bblank", "r1g_bodyswap_rot0_eval": "r1bswap", "r3g_bodyblank_rot0_eval": "r3bblank", "r3g_bodyswap_rot0_eval": "r3bswap",
           "r1blank_f25_rot0_eval": "blankf25", "r1blank_f50_rot0_eval": "blankf50", "r1g_f25_rot0_eval": "r1f25", "r1g_f50_rot0_eval": "r1f50", "r2g_s43_rot0_eval": "r2s43", "r2g_s44_rot0_eval": "r2s44",
           "base_retr_eval": "bretr", "base_const_eval": "bconst", "r1g_bodyperson_rot0_eval": "r1bperson", "r1g_bodystatic_rot0_eval": "r1bstatic", "r1g_bodyshuffle_rot0_eval": "r1bshuffle",
           "r3g_faceperson_rot0_eval": "r3fperson", "r3g_facestatic_rot0_eval": "r3fstatic", "r1g_liknone_rot0_eval": "r1lnone", "r1g_likswap_rot0_eval": "r1lswap"}
for sc_p in (R / "results/vl2/score_extra_rot0.json", R / "results/vl2/score_ladder_rot0.json"):
    if not sc_p.exists(): continue
    sc = json.load(open(sc_p))
    for tag, r in sc.items():
        if "__minus__" in tag:
            a_, b_ = tag.split("__minus__")
            if a_ not in FD_ROWS or b_ not in FD_ROWS: continue
            pre = f"fd.{FD_ROWS[a_]}-{FD_ROWS[b_]}"
            for m, v in r.items():
                if isinstance(v, list): put(f"{pre}.{m}.d", v[0], "delta"); put(f"{pre}.{m}.lo", v[1], "delta"); put(f"{pre}.{m}.hi", v[2], "delta")
            put(f"{pre}.n", r["n_events"], "int")
        elif tag in FD_ROWS:
            pre = f"fd.{FD_ROWS[tag]}"; put(f"{pre}.n", r["n_events"], "int"); put(f"{pre}.components", r["components"], "int")
            if "n_judged" in r: put(f"{pre}.n_judged", r["n_judged"], "int")
            for m, v in r.items():
                if isinstance(v, list):
                    kind = "f1" if m.startswith("len_") else "f2" if m in ("n_cues_gen", "n_events_gen") or m.startswith("vc_") else "acc"
                    put(f"{pre}.{m}", v[0], kind); put(f"{pre}.{m}.lo", v[1], kind); put(f"{pre}.{m}.hi", v[2], kind)
rd_p = R / "results/vl2/reader_rot0.json"   # text reader on generated behaviour lines (reader_vl2.py)
if rd_p.exists():
    rd = json.load(open(rd_p)); ref = rd["_reference"]; put("fd.reader.n", ref["n"], "int")
    for k, nm in (("prior", "prior"), ("transcript", "transcript"), ("behaviour", "behaviour"), ("behaviour+transcript", "both")): put(f"fd.reader.ref.{nm}", ref[k][0])
    for j, sfx in enumerate(("d", "lo", "hi")): put(f"fd.reader.ref.gain.{sfx}", ref["observer_gain"][j], "delta")
    for tag, r in rd.items():
        if tag not in FD_ROWS: continue
        pre = f"fd.reader.{FD_ROWS[tag]}"; put(f"{pre}.gen", r["gen_behaviour"][0]); put(f"{pre}.gent", r["gen_behaviour+transcript"][0])
        for j, sfx in enumerate(("d", "lo", "hi")): put(f"{pre}.gain.{sfx}", r["gain_over_transcript"][j], "delta"); put(f"{pre}.overprior.{sfx}", r["gen_minus_prior"][j], "delta")
# ---------------------------------------------------------------- extras on the test set (test_extras.py): subsets by text sufficiency
# (EXPLORATORY), frozen models on the test events, seed replicates; second judge (judge_compare.py)
def _tri(pre: str, v, kind: str = "delta") -> None:
    for j, sfx in enumerate(("d", "lo", "hi")): put(f"{pre}.{sfx}", v[j], kind)
def _acc(pre: str, v) -> None:
    put(pre, v[0]); put(f"{pre}.lo", v[1]); put(f"{pre}.hi", v[2])
xp = R / "results/vl2/extras_rot0.json"
if xp.exists():
    X = json.load(open(xp)); SUB = ("all", "ti", "ts", "vd", "imp", "nat")
    for s in SUB: put(f"x.n.{s}", X["_n"][s], "int"); put(f"x.components.{s}", X["_components"][s], "int")
    put("x.pct.ti", X["_n"]["ti"] / X["_n"]["all"], "pct")
    for row, nm in (("prior", "prior"), ("transcript", "transcript"), ("behaviour", "behaviour"), ("behaviour+transcript", "both")):
        for s in SUB: _acc(f"x.reader.{nm}.{s}", X["_reader"][row][s])
    for tag, r in X.items():
        if tag.startswith("_"): continue
        if "__minus__" in tag:
            a_, b_ = tag.split("__minus__")
            if a_ not in FD_ROWS or b_ not in FD_ROWS: continue
            for kind, rr in r.items():
                for s in SUB: _tri(f"x.{FD_ROWS[a_]}-{FD_ROWS[b_]}.{kind}.{s}", rr[s])
                _tri(f"x.{FD_ROWS[a_]}-{FD_ROWS[b_]}.{kind}.ti-ts", rr["ti_minus_ts"]); _tri(f"x.{FD_ROWS[a_]}-{FD_ROWS[b_]}.{kind}.vd-ts", rr["vd_minus_ts"])
        elif tag in FD_ROWS:
            for kind, rr in r.items():
                for s in SUB: _acc(f"x.{FD_ROWS[tag]}.{kind}.{s}", rr[s])
    for model in ("omni", "ming"):
        fz = X.get(f"_frozen_{model}", {})
        for c, rr in fz.items():
            if "__minus__" in c:
                pre = f"xf.{model}.{c.replace('__minus__', '-')}"
                for s in SUB: _tri(f"{pre}.{s}", rr[s])
                _tri(f"{pre}.ti-ts", rr["ti_minus_ts"]); put(f"{pre}.n", rr["all"][3], "int")
            else:
                for s in SUB: _acc(f"xf.{model}.{c}.{s}", rr[s])
                put(f"xf.{model}.{c}.n", rr["all"][3], "int")
    for fam, r in X.get("_seedavg", {}).items():
        pre = f"xs.{fam.replace('__minus__', '-')}"
        for kind, rr in r.items():
            put(f"{pre}.{kind}.seeds", rr["n_seeds"], "int")
            if kind == "desc":
                for m in ("tem", "ev_F_per_event", "vc_avg", "cue_F1_llm"): _tri(f"{pre}.{m}", rr[m])
                for m in ("tem", "ev_F_per_event", "cue_F1_llm"):
                    for cn in ("imp", "nat"):
                        if f"{m}_{cn}" in rr: _tri(f"{pre}.{m}.{cn}", rr[f"{m}_{cn}"])
            elif "__minus__" in fam:
                for s in SUB: _tri(f"{pre}.{kind}.{s}", rr[s])
                _tri(f"{pre}.{kind}.ti-ts", rr["ti_minus_ts"])
            else:
                put(f"{pre}.{kind}.mean", rr["mean"]); put(f"{pre}.{kind}.sd", rr["sd"]); put(f"{pre}.{kind}.min", rr["min"]); put(f"{pre}.{kind}.max", rr["max"])
# spread over seeds of the measures that are not paired per event here (cue F1, event F, TEM), from the score files
_sc = {}
for sc_p in (R / "results/vl2/score_extra_rot0.json", R / "results/vl2/score_ladder_rot0.json"):
    if sc_p.exists(): _sc.update({k: v for k, v in json.load(open(sc_p)).items() if "__minus__" not in k})
for fam, tags in {"gblank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "gbody": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"], "blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"],
                  "face": ["r3g_rot0_eval", "r3g_s43_rot0_eval", "r3g_s44_rot0_eval"], "fixed": ["r2g_rot0_eval", "r2g_s43_rot0_eval", "r2g_s44_rot0_eval"]}.items():
    for m in ("cue_F1_llm", "autodq_F", "tem", "vc_avg"):
        v = [_sc[t][m][0] for t in tags if t in _sc and m in _sc[t] and _sc[t][m][0] is not None]
        if v:
            kind = "f2" if m == "vc_avg" else "acc"
            put(f"xs.{fam}.{m}.seeds", len(v), "int"); put(f"xs.{fam}.{m}.mean", float(np.mean(v)), kind); put(f"xs.{fam}.{m}.min", min(v), kind); put(f"xs.{fam}.{m}.max", max(v), kind)
            put(f"xs.{fam}.{m}.sd", float(np.std(v, ddof=1)) if len(v) > 1 else None, kind)
cx_p = R / "results/vl2/cue_extras_rot0.json"   # cue F1 by body region and with a second parser (cue_extras.py)
if cx_p.exists():
    CX = json.load(open(cx_p)); RG = ("face", "head", "hands", "posture", "all")
    for sec, pre0 in (("region", "cr"), ("parser_granite", "cp")):
        if sec not in CX: continue
        grp = RG if sec == "region" else ("all",)
        for g_ in grp: put(f"{pre0}.ref.{g_}", CX[sec]["_ref_cited"][g_], "f2")
        for tag, r in CX[sec].items():
            if tag == "_families":
                for fam, rr in r.items():
                    pre = f"crs.{fam.replace('__minus__', '-')}"
                    for g_ in RG:
                        if "__minus__" in fam: _tri(f"{pre}.{g_}", rr[g_])
                        else: put(f"{pre}.{g_}.mean", rr[g_]["mean"]); put(f"{pre}.{g_}.min", rr[g_]["min"]); put(f"{pre}.{g_}.max", rr[g_]["max"]); put(f"{pre}.{g_}.seeds", rr[g_]["n_seeds"], "int")
            elif tag.startswith("_"): continue
            elif "__minus__" in tag:
                a_, b_ = tag.split("__minus__")
                if a_ in FD_ROWS and b_ in FD_ROWS:
                    for g_ in grp: _tri(f"{pre0}.{FD_ROWS[a_]}-{FD_ROWS[b_]}.{g_}", r[g_]["F1"])
            elif tag in FD_ROWS:
                for g_ in grp:
                    for nm in ("P", "R", "F1"): put(f"{pre0}.{FD_ROWS[tag]}.{g_}.{nm}", r[g_][nm][0])
                    put(f"{pre0}.{FD_ROWS[tag]}.{g_}.F1.lo", r[g_]["F1"][1]); put(f"{pre0}.{FD_ROWS[tag]}.{g_}.F1.hi", r[g_]["F1"][2])
# automated check of the fixed split (revision, M7): identifiers shared between the sets, and test texts that occur verbatim in training
_sd, _ss = R / "manifests/facedyn_data.parquet", R / "manifests/facedyn_split.parquet"
if _sd.exists() and _ss.exists():
    import re as _re
    import pandas as _pd
    _d = _pd.read_parquet(_sd).merge(_pd.read_parquet(_ss)[["event_id", "split"]], on="event_id"); _tk = _d.event_id.str.split("_")
    _d["person_"] = _tk.str[0] + "_" + _tk.str[3].str.replace(r"[AB]$", "", regex=True); _d["inter_"] = _tk.str[0] + "_" + _tk.str[1] + "_" + _tk.str[2]; _d["session_"] = _tk.str[0] + "_" + _tk.str[1]
    for _c, _nm in (("person_", "person"), ("inter_", "interaction"), ("session_", "session")):
        _s = {k: set(g[_c]) for k, g in _d.groupby("split")}
        put(f"splitcheck.{_nm}.shared", len((_s["train"] & _s["test"]) | (_s["train"] & _s["val"]) | (_s["val"] & _s["test"])), "int"); put(f"splitcheck.{_nm}.test", len(_s["test"]), "int"); put(f"splitcheck.{_nm}.train", len(_s["train"]), "int")
    _nrm = lambda x: " ".join(_re.findall(r"[a-z]+", str(x).lower()))
    for _c in ("behaviour", "state", "transcript"):
        _tr = set(_d[_d.split == "train"][_c].map(_nrm)); _te = _d[_d.split == "test"][_c].map(_nrm)
        put(f"splitcheck.verbatim.{_c}", int(_te.isin(_tr).sum()), "int"); put(f"splitcheck.verbatim.{_c}.pct", float(_te.isin(_tr).mean()), "pct")
# OmniHead (make_oh_features.py, oh_cue_agreement.py, make_oh_text.py; diagnostic of the head box repo/_work/oh_boxdiag.py)
_ohi = R.parent / "data/facedyn/oh_index.parquet"
if _ohi.exists():
    import pandas as _pd2
    _o = _pd2.read_parquet(_ohi); _ok = _o[_o.status == "ok"]; put("fd.oh.events", len(_o), "int"); put("fd.oh.ok", len(_ok), "int"); put("fd.oh.all16_pct", float((_ok.n_anchor_in_track == 16).mean()), "pct")
    put("fd.oh.head_w", float(_ok.head_width_mean.median()), "int"); put("fd.oh.head_w.p10", float(_ok.head_width_mean.quantile(.1)), "int"); put("fd.oh.head_w.p90", float(_ok.head_width_mean.quantile(.9)), "int")
    put("fd.oh.tok_per_t", 8, "int"); put("fd.oh.tokens", 128, "int"); put("fd.oh.tasks", 7, "int"); put("fd.oh.min_head", 40, "int")
    put("fd.oh.win", 16, "int"); put("fd.oh.smooth", 5, "int"); put("fd.oh.crop_px", 224, "int"); N["fd.oh.det_conf"] = "0.5"; N["fd.oh.crop_scale"] = "1.1"; N["fd.oh.blink_thr"] = "0.65"; put("fd.oh.dim", 256, "int")
_ohc = R / "results/vl2/oh_cues.json"
if _ohc.exists():
    for _r in json.load(open(_ohc))["rows"]:
        _k = f"ohc.{_r['cue']}.{'imp' if _r['condition'] == 'improvised' else 'nat'}"; put(_k + ".auc", _r["auc"]); put(_k + ".lo", _r["lo"]); put(_k + ".hi", _r["hi"]); put(_k + ".n_pos", _r["n_pos"], "int")
_oht = R / "manifests/oh_text.parquet"
if _oht.exists():
    import pandas as _pd2
    put("fd.oht.words", float(_pd2.read_parquet(_oht).oh_text.str.split().str.len().median()), "int")
to_p = R / "results/vl2/tem_order_rot0.json"   # TEM with the generated events in random order (tem_order.py)
if to_p.exists():
    TO = json.load(open(to_p))
    for k, v in TO.items():
        if k.startswith("seedavg_"):
            pair, nm = k[len("seedavg_"):].rsplit("__", 1); _tri(f"to.seed.{pair.replace('__minus__', '-')}.{nm}", v)
        elif k in FD_ROWS:
            put(f"to.{FD_ROWS[k]}.tem", v["tem"][0]); put(f"to.{FD_ROWS[k]}.tem_shuffled", v["tem_shuffled"][0]); _tri(f"to.{FD_ROWS[k]}.diff", v["own_minus_shuffled"]); put(f"to.{FD_ROWS[k]}.two", v["two_or_more_matched"], "pct")
    _d = [v["own_minus_shuffled"][0] for k, v in TO.items() if not k.startswith("seedavg_")]; put("to.diff.max", max(_d), "delta"); put("to.diff.min", min(_d), "delta")
    _w = [v["two_or_more_matched"] for k, v in TO.items() if not k.startswith("seedavg_")]; put("to.two.max", max(_w), "pct"); put("to.two.min", min(_w), "pct"); put("to.n_models", len(_d), "int")
rv_p = R / "results/vl2/review_rot0.json"   # analyses added in revision (review_extras.py)
if rv_p.exists():
    RV = json.load(open(rv_p))
    def _sm(pre, sm):   # direct score of the generated state sentence: per model, paired differences, seed averages
        for k, v in sm.items():
            if k.startswith("seedavg_"):
                nm = k[len("seedavg_"):].replace("__minus__", "-")
                if isinstance(v, list): _tri(f"{pre}.seed.{nm}", v)
                else: put(f"{pre}.seed.{nm}.mean", v["mean"]); put(f"{pre}.seed.{nm}.min", v["min"]); put(f"{pre}.seed.{nm}.max", v["max"])
            elif "__minus__" in k:
                a_, b_ = k.split("__minus__")
                if a_ in FD_ROWS and b_ in FD_ROWS: _tri(f"{pre}.{FD_ROWS[a_]}-{FD_ROWS[b_]}", v)
            elif k in FD_ROWS:
                _acc(f"{pre}.{FD_ROWS[k]}", v["acc"]); put(f"{pre}.{FD_ROWS[k]}.empty", v["empty"], "pct")
    _sm("rv.sm", RV.get("state_match", {}))
    _nli_p = R / "results/vl2/review_nli_rot0.json"   # the same score with an entailment model (state_match_nli.py)
    if _nli_p.exists(): _sm("rv.smn", json.load(open(_nli_p)).get("state_match_nli", {}))
    for t_, r in RV.get("letter_mass", {}).items():
        if t_ in FD_ROWS: put(f"rv.lm.{FD_ROWS[t_]}.mass", r["mass"]); put(f"rv.lm.{FD_ROWS[t_]}.share_low", r["share_low"], "pct"); put(f"rv.lm.{FD_ROWS[t_]}.acc_high", r["acc_high"])
    for kind, r in RV.get("interaction", {}).items():
        for m, v in r.items(): _tri(f"rv.int.{kind}.{m}", v)
    for s_, n_ in RV.get("_pool_n", {}).items(): put(f"rv.pool.n.{s_}", n_, "int")
    for name, r in RV.get("pools", {}).items():
        nm = name.replace("__minus__", "-").replace("frozen_", "f")
        for s_, v in r.items():
            if "__minus__" in name: _tri(f"rv.pool.{nm}.{s_}", v)
            else: _acc(f"rv.pool.{nm}.{s_}", v)
    for pair, r in RV.get("loco", {}).items():
        for m, v in r.items():
            for q in ("all", "min", "max"): put(f"rv.loco.{pair.replace('__minus__', '-')}.{m}.{q}", v[q], "delta")
    AU = RV.get("audit", {})
    for k in ("inferential", "state_word", "movement_only", "test_movement_only"):
        if k in AU: put(f"rv.audit.{k}", AU[k], "pct")
    for k in ("n_core", "frozen_n", "frozen_movement_only_n"):
        if k in AU: put(f"rv.audit.{k}", AU[k], "int")
    for k, v in AU.items():
        if isinstance(v, dict):
            for s_, vv in v.items(): _tri(f"rv.audit.{k}.{s_}", vv); put(f"rv.audit.{k}.{s_}.n", vv[3], "int")
    T1 = RV.get("t1_paired", {})
    if T1:
        put("rv.t1.rows", len(T1), "int"); put("rv.t1.rows_above", sum(1 for v in T1.values() if v["lo"] > 0), "int"); put("rv.t1.rows_below", sum(1 for v in T1.values() if v["hi"] < 0), "int")
        for k, v in T1.items(): _tri(f"rv.t1.{k}", [v["d"], v["lo"], v["hi"]])
jc_p = R / "results/vl2/judge_compare_q32.json"
if jc_p.exists():
    JC = json.load(open(jc_p)); put("jc.n", JC["_n"], "int"); put("jc.components", JC["_components"], "int")
    for tag, r in JC.items():
        if tag.startswith("_"): continue
        if "__minus__" in tag:
            a_, b_ = tag.split("__minus__")
            if a_ in FD_ROWS and b_ in FD_ROWS:
                for jn, rr in r.items():
                    for m, v in rr.items(): _tri(f"jc.{FD_ROWS[a_]}-{FD_ROWS[b_]}.{'main' if jn == 'main' else 'second'}.{m}", v)
        elif tag in FD_ROWS:
            for jn in r:
                if jn == "spearman":
                    for m, v in r[jn].items(): put(f"jc.{FD_ROWS[tag]}.rho.{m}", v, "f2")
                else:
                    for m, v in r[jn].items(): put(f"jc.{FD_ROWS[tag]}.{'main' if jn == 'main' else 'second'}.{m}", v[0], "f2" if m == "vc_avg" else "acc")
    for m, r in JC.get("_ranking", {}).items(): put(f"jc.tau.{m}", r["kendall_tau"], "f2")
# ---------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
# the control with the body frames in both streams is scored as (control - tracked face stream); the text reports the tracked stream
# minus the control, i.e. the same paired difference with the sign reversed and the interval ends exchanged
_neg = lambda s: ("-" + s[1:]) if s.startswith("+") else ("+" + s[1:]) if s.startswith("-") else s
for _k in [k for k in list(N) if k.startswith("fd.r5-r3.") and k.endswith(".d")]:
    _b = _k[:-2]; _m = "fd.r3-r5." + _b[len("fd.r5-r3."):]
    if _b + ".lo" in N and _b + ".hi" in N and all(N[_b + s][:1] in "+-" for s in (".d", ".lo", ".hi")):
        N[_m + ".d"] = _neg(N[_k]); N[_m + ".lo"] = _neg(N[_b + ".hi"]); N[_m + ".hi"] = _neg(N[_b + ".lo"])

with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% GENERATED by paper/make_numbers.py -- do not edit\n\\makeatletter\n")
    fh.write("\\newcommand{\\val}[1]{\\@ifundefined{num@#1}{\\PackageError{numbers}{Undefined number key: #1}{Run make_numbers.py}}{\\@nameuse{num@#1}}}\n")
    for k in sorted(N): fh.write(f"\\@namedef{{num@{k}}}{{{N[k]}}}\n")
    fh.write("\\makeatother\n")
(OUT / "numbers_index.txt").write_text("\n".join(f"{k} = {N[k].replace('{,}', ',')}" for k in sorted(N)) + "\n")
print(f"wrote {len(N)} numbers to {OUT / 'numbers.tex'}")
