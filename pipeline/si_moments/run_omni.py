#!/usr/bin/env python3
"""S2.2 / E1 adapter for Qwen2.5-Omni: one media encode per (event, condition), then every question is a
cached-prefix continuation. Deterministic logit readouts, no generation.
Conditions (proposal §05 + task/metric draft):
  C0 options only | C1 transcript | C2 dyad audio + transcript | C3 dyad video+audio + transcript
  C4 target video+audio + transcript | V muted target video | SHUF muted target video from another moment of the
  same person + target audio + transcript | ORACLE observer 3P-V text + transcript
Tasks:
  t2  2AFC state reading (3P-IS), both orders, p(true) from A/B logits
  t1  cue perception: per cue p(yes) from a yes/no question and the length-normalised log-likelihood of a statement
Output: results/omni/<tag>/{t2,t1}_shard<k>.csv, timing in the same rows. Idempotent per (event, condition).
  run_omni.py --tag smoke --events dev150 --limit 30 --conditions all --tasks t2,t1"""
from __future__ import annotations
import argparse, copy, csv, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_cheap import load_words, dialogue, clean  # noqa: E402
from si_root import ROOT


R = ROOT
MODEL = "Qwen/Qwen2.5-Omni-7B"
ALL_COND = ["C0", "C1", "C2", "C3", "C4", "V", "SHUF", "ORACLE"]
L_HIST, MAX_S = 5.0, 30.0
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and "
          "visual inputs, as well as generating text and speech.")
Q_STATE = "Which option best matches an observer's interpretation of the TARGET participant's internal state during the marked interval?"
CUES_T1 = [  # key, yes/no phrase, statement
    ("head_nod", "nod the head", "The person nodded."),
    ("head_shake", "shake the head", "The person shook the head."),
    ("head_tilt", "tilt the head to one side or forward", "The person tilted the head."),
    ("brows_raise", "raise the eyebrows", "The person raised the eyebrows."),
    ("brows_frown", "frown or furrow the brow", "The person frowned."),
    ("mouth_smile", "smile", "The person smiled."),
    ("mouth_laugh", "laugh", "The person laughed."),
    ("hands_gesture", "move the hands or arms in a gesture", "The person gestured with the hands."),
    ("hands_self_touch", "touch their own face, head, neck or body with a hand", "The person touched their own face or body."),
    ("hands_clasp", "hold or clasp the two hands together", "The person clasped the hands together."),
    ("posture_lean_forward", "lean forward", "The person leaned forward."),
    ("eyes_look_away", "look away from the other person", "The person looked away."),
]

def ensure_audio(eid: str, kind: str) -> Path:
    """kind = dyad (both people, mono mix) or target (solo clip audio). Cached under data/omni_media/audio."""
    out = R / "data/omni_media/audio" / f"{eid}_{kind}.wav"
    if out.exists() and out.stat().st_size > 1000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    src = R / "data/omni_media" / ("dyad" if kind == "dyad" else "solo") / f"{eid}.mp4"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(out)],
                       check=True, timeout=120)
    except subprocess.CalledProcessError as e:  # e.g. a clip without an audio track
        out.unlink(missing_ok=True); raise RuntimeError(f"no audio for {eid} ({kind})") from e
    return out

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--events", default="dev150", choices=["dev150", "panel500", "panel100", "test", "all", "paired_dev"])
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--conditions", default="all"); ap.add_argument("--tasks", default="t2,t1")
    ap.add_argument("--d-ranks", default="0"); ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--max-pixels", type=int, default=200704)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--solo-dir", default="solo", help="subfolder of data/omni_media holding the target clips; 'static' = single-frame control (added 15 Nov)")
    ap.add_argument("--ref", default="3pis", choices=["3pis", "1pis"], help="state reference for T2: observer (3P-IS) or participant (1P-IS, all paired moments)")
    a = ap.parse_args()
    conds = ALL_COND if a.conditions == "all" else a.conditions.split(",")
    tasks = a.tasks.split(","); dranks = [int(x) for x in a.d_ranks.split(",")]
    man = R / "pipeline/manifests"
    ce = pd.read_parquet(man / "core_events.parquet").set_index("event_id")
    part = pd.read_parquet(man / "partition.parquet").set_index("event_id")
    cand = pd.read_parquet(man / f"cand_2afc_{a.ref}.parquet"); cand = cand[cand.d_rank.isin(dranks)]
    ref_col = "text_3p_is" if a.ref == "3pis" else "text_1p_is"
    if a.ref == "1pis":
        sel = part[part.index.isin(cand.event_id)]  # all paired moments with a distractor, core or not
    else:
        if a.events == "paired_dev":   # paired moments outside the test split, so T3 has a 3P-IS row for every paired core event
            sel = part[part.core & (part.split == "dev") & (part.paired_1p_3p == True)]  # noqa: E712
        else:
            sel = part[part.core] if a.events == "all" else part[part[a.events]] if a.events != "test" else part[part.core & (part.split == "test")]
    eids = sorted(sel.index)
    if a.limit:
        eids = list(np.random.default_rng(0).choice(eids, size=min(a.limit, len(eids)), replace=False))
    eids = eids[a.shard::a.n_shards]
    acq = {r["file_id"]: r for r in csv.DictReader((man / "acquisition_filelist.csv").open())}
    tasks_csv = {t["crop_id"]: t for t in csv.DictReader((man / "crop_tasks.csv").open())}
    cmap = {(r.event_id, r.role): r.crop_id for r in pd.read_csv(man / "crop_map.csv").itertuples(False)}
    out = R / "pipeline/results/omni" / a.tag; out.mkdir(parents=True, exist_ok=True)
    f2, f1 = out / f"t2_shard{a.shard}.csv", out / f"t1_shard{a.shard}.csv"
    done = set()
    for f in (f2, f1):
        if f.exists() and f.stat().st_size > 0:
            done |= {(r.event_id, r.condition) for r in pd.read_csv(f).itertuples()}
    rng = np.random.default_rng(a.seed)
    print(f"{len(eids)} events x {len(conds)} conditions, tasks {tasks}, {len(done)} (event, condition) done", flush=True)
    if a.dry_run:
        return 0
    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL); tok = proc.tokenizer
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    ids_of = lambda s: tok.encode(s, add_special_tokens=False)
    YES, NO = [ids_of(x)[0] for x in ("yes", "Yes")], [ids_of(x)[0] for x in ("no", "No")]
    A_, B_ = [ids_of(x)[0] for x in ("A", " A")], [ids_of(x)[0] for x in ("B", " B")]
    words_cache: dict[str, list] = {}

    @torch.inference_mode()
    def encode_prefix(content: list[dict], use_audio: bool):
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content + [{"type": "text", "text": "@@SPLIT@@"}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        pre, post = text.split("@@SPLIT@@")
        audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio)
        inputs = proc(text=pre, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=use_audio).to("cuda")
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(model.dtype)
        o = model(**inputs, use_cache=True, use_audio_in_video=use_audio)
        return o.past_key_values, inputs["input_ids"].shape[1], post

    @torch.inference_mode()
    def continue_logits(past, plen: int, text: str):
        ids = torch.tensor([ids_of(text)], device="cuda"); n = ids.shape[1]
        o = model(input_ids=ids, past_key_values=copy.deepcopy(past), cache_position=torch.arange(plen, plen + n, device="cuda"), use_cache=False)
        return o.logits[0].float().log_softmax(-1), ids[0]

    def two_way(lp_last, g1: list[int], g2: list[int]) -> tuple[float, float]:
        p1, p2 = torch.logsumexp(lp_last[g1], 0), torch.logsumexp(lp_last[g2], 0)
        mass = float(torch.exp(p1) + torch.exp(p2))
        return float(torch.softmax(torch.stack([p1, p2]), 0)[0]), mass

    w2 = csv.DictWriter(f2.open("a", newline=""), fieldnames=["event_id", "condition", "d_rank", "order", "p_true", "ab_mass", "a", "prefix_s", "cont_s", "prefix_tokens"])
    w1 = csv.DictWriter(f1.open("a", newline=""), fieldnames=["event_id", "condition", "cue", "p_yes", "yn_mass", "ll_statement", "prefix_s", "cont_s", "prefix_tokens"])
    if f2.stat().st_size == 0: w2.writeheader()
    if f1.stat().st_size == 0: w1.writeheader()
    t_all = time.time(); n_done = 0
    for eid in eids:
        if eid not in ce.index or (eid, "target") not in cmap: continue
        r = ce.loc[eid]; tcid = cmap[(eid, "target")]; w0 = float(tasks_csv[tcid]["w0"])
        end = float(r.canon_end); start = max(float(r.canon_start) - L_HIST, end - MAX_S, w0)
        s0, s1 = float(r.canon_start) - start, end - start
        for f in (r.target_file_id, r.partner_file_id):
            if f not in words_cache: words_cache[f] = load_words(f, acq)
        _, _, dial = dialogue(words_cache[r.target_file_id], words_cache[r.partner_file_id], start, end)
        header = (f"The target is the participant labeled TARGET{' (left panel when two panels are shown)' if True else ''}. "
                  f"Use only the supplied conversation evidence. The interval of interest is {s0:.1f} to {s1:.1f} seconds within this clip.")
        solo, dyad = R / "data/omni_media" / a.solo_dir / f"{eid}.mp4", R / "data/omni_media/dyad" / f"{eid}.mp4"
        cands = cand[cand.event_id == eid]
        for cond in conds:
            if (eid, cond) in done: continue
            content, use_audio, evidence = [], False, []
            if cond in ("C2", "C3", "C4", "V") and not (dyad if cond in ("C2", "C3") else solo).exists():
                print(f"  skip {eid} {cond}: clip missing", flush=True); continue
            try:
                if cond in ("C2",): ensure_audio(eid, "dyad")
                if cond in ("SHUF",): ensure_audio(eid, "target")
            except Exception as e:  # noqa: BLE001
                print(f"  skip {eid} {cond}: audio extraction failed ({type(e).__name__})", flush=True); continue
            if cond == "C1": evidence.append("Transcript:\n" + (dial or "(no speech)"))
            elif cond == "C2": content = [{"type": "audio", "audio": "PENDING"}]; evidence.append("Transcript:\n" + (dial or "(no speech)"))
            elif cond == "C3": content = [{"type": "video", "video": str(dyad), "fps": a.fps, "max_pixels": a.max_pixels}]; use_audio = True; evidence.append("Transcript:\n" + (dial or "(no speech)"))
            elif cond == "C4": content = [{"type": "video", "video": str(solo), "fps": a.fps, "max_pixels": a.max_pixels}]; use_audio = True; evidence.append("Transcript:\n" + (dial or "(no speech)"))
            elif cond == "V": content = [{"type": "video", "video": str(solo), "fps": a.fps, "max_pixels": a.max_pixels}]
            elif cond == "SHUF":
                others = ce[(ce.target_key == r.target_key) & (ce.core) & (ce.index != eid) & ((ce.target_file_id != r.target_file_id) | (ce.canon_end < r.canon_start - 10) | (ce.canon_start > r.canon_end + 10))]
                if not len(others): continue
                oe = str(rng.choice(sorted(others.index)))
                if not solo.exists(): print(f"  skip {eid} SHUF: clip missing", flush=True); continue
                content = [{"type": "video", "video": str(R / "data/omni_media/solo" / f"{oe}.mp4"), "fps": a.fps, "max_pixels": a.max_pixels},
                           {"type": "audio", "audio": "PENDING"}]
                evidence.append("Transcript:\n" + (dial or "(no speech)"))
            elif cond == "ORACLE": evidence.append(f"Observed behaviour of the TARGET: {clean(r.text_3p_v)}"); evidence.append("Transcript:\n" + (dial or "(no speech)"))
            lead = header + ("\n" + "\n".join(evidence) if evidence else "") + "\n\n"
            try:
                if cond in ("C2", "SHUF"):  # audio wavs are built here so a failure skips only this cell
                    content = [c if c.get("type") != "audio" else {"type": "audio", "audio": str(ensure_audio(eid, "dyad" if cond == "C2" else "target"))} for c in content]
                t0 = time.time(); past, plen, post = encode_prefix(content, use_audio); tp = time.time() - t0
                if "t2" in tasks:
                    for c in cands.itertuples():
                        true_text = clean(getattr(r, ref_col))
                        for order in (0, 1):
                            A, B = (true_text, c.d_text) if order == 0 else (c.d_text, true_text)
                            q = lead + f"{Q_STATE}\nA. {A}\nB. {B}\nReturn only the letter of the best-matching option. Do not provide an explanation."
                            t1_ = time.time(); lp, _ = continue_logits(past, plen, q + post); tc = time.time() - t1_
                            p_first, mass = two_way(lp[-1], A_, B_); p_true = p_first if order == 0 else 1 - p_first
                            w2.writerow({"event_id": eid, "condition": cond, "d_rank": c.d_rank, "order": order, "p_true": round(p_true, 4), "ab_mass": round(mass, 3),
                                         "a": int(p_true > 0.5), "prefix_s": round(tp, 2), "cont_s": round(tc, 3), "prefix_tokens": plen})
                if "t1" in tasks and cond in ("V", "C4", "C3", "SHUF", "C1", "C0"):
                    for key, phrase, stmt in CUES_T1:
                        q = lead + f"Does the TARGET person {phrase} during the marked interval? Answer yes or no."
                        t1_ = time.time(); lp, _ = continue_logits(past, plen, q + post); p_yes, mass = two_way(lp[-1], YES, NO)
                        q2 = lead + "Describe the TARGET person's visible behaviour during the marked interval."
                        lp2, ids2 = continue_logits(past, plen, q2 + post + stmt)
                        n_s = len(ids_of(stmt)); ll = float(lp2[torch.arange(len(ids2) - n_s - 1, len(ids2) - 1), ids2[-n_s:]].sum() / n_s); tc = time.time() - t1_
                        w1.writerow({"event_id": eid, "condition": cond, "cue": key, "p_yes": round(p_yes, 4), "yn_mass": round(mass, 3), "ll_statement": round(ll, 4),
                                     "prefix_s": round(tp, 2), "cont_s": round(tc, 3), "prefix_tokens": plen})
                del past; torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                print(f"  error {eid} {cond}: {type(e).__name__}: {str(e)[:160]}", flush=True); torch.cuda.empty_cache(); continue
            n_done += 1
        if n_done and n_done % 8 == 0:
            print(f"  {eid[:40]} done, {n_done} (event,condition) cells, {time.time() - t_all:.0f}s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print(f"DONE {n_done} cells in {time.time() - t_all:.0f}s; peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
