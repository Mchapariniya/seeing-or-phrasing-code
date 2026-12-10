#!/usr/bin/env python3
"""FaceDyn evaluation of one rung on its evaluation fold (out-of-fold events only).
 --adapter none            R0: base VideoLLaMA2 zero-shot
 --adapter <tag>           models/facedyn/<tag> (LoRA + projector) trained by train_vl2.py; --rung must match the training rung
For every event of fold --rotation:
  gen     greedy description 'Behaviour: ... State: ...' (max 90 new tokens)
  letter  state 2AFC with the letter readout (same question and candidates as for the frozen models), both orders, 3 distractors
  lik     state 2AFC by likelihood: mean token log-probability of 'State: <text>' after the prompt and the model's own generated
          behaviour line, true vs distractor
Outputs: results/vl2/<out-tag>/{gen.csv, letter.csv, lik.csv}
  eval_vl2.py --out-tag r1_rot0_eval --adapter r1_rot0 --rung R1 --rotation 0 [--limit 40]"""
from __future__ import annotations
import argparse, csv, time
import numpy as np, pandas as pd
from vl2_core import R, VL2, system_message, user_text, prompt_ids, INTRO, INTRO_FACE

Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out-tag", required=True); ap.add_argument("--adapter", default="none"); ap.add_argument("--rung", default="R1", choices=["R1", "R2", "R3", "R4", "R5", "R6"])
    ap.add_argument("--rotation", type=int, default=0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--no-transcript", action="store_true"); ap.add_argument("--modes", default="gen,letter,lik")
    ap.add_argument("--oh-text", action="store_true", help="OmniHead's labels as one line of text after the transcript (make_oh_text.py)"); ap.add_argument("--oh-text-test", default="own", choices=["own", "swap", "none"], help="test-time replacement of that line: the line of the swap donor (another component), or no line")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--face-only", action="store_true", help="diagnostic: the single video stream is the tracked face frames instead of the body frames"); ap.add_argument("--blank-video", action="store_true", help="control: body frames replaced by black frames")
    ap.add_argument("--face-test", default="own", choices=["own", "blank", "swap", "person", "static", "shuffle"], help="R3 only, test time: second stream = the event's own face frames, black frames, or the face frames of another test event from a different component")
    ap.add_argument("--body-test", default="own", choices=["own", "blank", "swap", "person", "static", "shuffle"], help="test time: first stream = the event's own body frames, black frames, or the body frames of another test event from a different component")
    # further replacements at test time (revision): person = frames of ANOTHER moment of the SAME target person (another interaction if there is one, otherwise a moment of the
    # same interaction that does not overlap); static = the middle frame repeated; shuffle = the 16 frames in a fixed random order. Moments without a same-person partner keep
    # their own frames and are listed with partner = "" in <out>/replacement_map.csv, which holds the partner of every moment for every replacement used.
    ap.add_argument("--lik-prefix", default="own", choices=["own", "none", "swap"], help="likelihood readout: behaviour line before 'State:' = the model's own generated line, none, or the generated line of the swap partner (from --prefix-from)")
    ap.add_argument("--prefix-from", default="", help="evaluation tag whose gen.csv gives the behaviour lines for --lik-prefix swap"); a = ap.parse_args()
    assert not (a.face_only and a.body_test != "own"), "--body-test replaces the body frames; it is not defined together with --face-only"
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames & (d.fold == a.rotation)].sort_values("event_id")
    if a.limit: d = d.sample(n=min(a.limit, len(d)), random_state=0).sort_values("event_id")
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); out = R / "pipeline/results/vl2" / a.out_tag; out.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out / "gen.csv").event_id) if (out / "gen.csv").exists() and (out / "gen.csv").stat().st_size > 50 else set()
    print(f"fold {a.rotation}: {len(d)} events, {len(done)} done; adapter {a.adapter}; rung {a.rung}; modes {a.modes}", flush=True)
    if a.dry_run: return 0
    import torch
    m = VL2(); tok = m.tok; sysmsg = system_message(); model = m.model.to(torch.bfloat16); n_video = 2 if a.rung in ("R2", "R3", "R4", "R5", "R6") else 1
    if a.rung in ("R4", "R6"):
        from vl2_core import add_face_projector, FaceFeatures
        add_face_projector(model); fx = FaceFeatures("oh" if a.rung == "R6" else "fx")
    swap = {}
    assert a.face_test == "own" or a.rung == "R3", "--face-test is defined for the face-stream model (R3) only"
    need_swap = "swap" in (a.face_test, a.body_test) or a.lik_prefix == "swap" or a.oh_text_test == "swap"; need_person = "person" in (a.face_test, a.body_test); person = {}
    if need_swap:
        full = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); full = full[full.has_frames & (full.fold == a.rotation)].sort_values("event_id").reset_index(drop=True); n_ = len(full)
        for i, r_ in enumerate(full.itertuples()):   # deterministic partner half the list away, moved on until it is from another component
            j = (i + n_ // 2) % n_
            while full.component_id[j] == r_.component_id: j = (j + 1) % n_
            swap[r_.event_id] = full.frames[j]
        print(f"test-time replacement (face {a.face_test}, body {a.body_test}): {len(swap)} partners, all from a different component", flush=True)
    if need_person:
        full = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); full = full[full.has_frames & (full.fold == a.rotation)].sort_values("event_id").reset_index(drop=True)
        parts_ = full.event_id.str.split("_"); full["person_"] = parts_.str[0] + "_" + parts_.str[3]; full["inter_"] = parts_.str[0] + "_" + parts_.str[1] + "_" + parts_.str[2]; full["t0_"] = parts_.str[4].astype(float); full["t1_"] = parts_.str[5].astype(float)
        for _, g_ in full.groupby("person_"):
            g_ = g_.reset_index(drop=True); n_ = len(g_)
            for i in range(n_):
                r_ = g_.iloc[i]; order_ = [(i + k) % n_ for k in range(1, n_)]   # the next moments of the person in identifier order, circular
                oth = [j for j in order_ if g_.inter_[j] != r_.inter_] or [j for j in order_ if g_.t1_[j] + 30 <= r_.t0_ or g_.t0_[j] >= r_.t1_ + 30]
                person[r_.event_id] = (g_.event_id[oth[0]], g_.frames[oth[0]]) if oth else ("", r_.frames)
        print(f"same-person replacement: {sum(1 for v in person.values() if v[0])} of {len(person)} moments have a partner", flush=True)
    rs = np.random.default_rng(0); perm = {e: rs.permutation(16) for e in sorted(d.event_id)}
    def alt(kind, key, r, z):   # frames of stream `key` ("body" or "face") under a replacement
        if kind == "blank": return np.zeros_like(z[key])
        if kind == "swap": return np.load(swap[r.event_id])[key]
        if kind == "person": return np.load(person[r.event_id][1])[key]
        if kind == "static": return np.repeat(z[key][len(z[key]) // 2][None], len(z[key]), 0)
        if kind == "shuffle": return z[key][perm[r.event_id]]
        return z[key]
    import csv as _csv
    with (out / "replacement_map.csv").open("w", newline="") as fh_:
        w_ = _csv.writer(fh_); w_.writerow(["event_id", "swap_partner_frames", "person_partner"])
        for e_ in sorted(d.event_id): w_.writerow([e_, str(swap.get(e_, "")).split("/")[-1].replace(".npz", ""), person.get(e_, ("",))[0]])
    prefix_gen = {}; oh_text = dict(pd.read_parquet(R / "pipeline/manifests/oh_text.parquet")[["event_id", "oh_text"]].itertuples(index=False)) if a.oh_text else {}
    if a.lik_prefix == "swap":
        assert a.prefix_from, "--lik-prefix swap needs --prefix-from"; g_ = pd.read_csv(R / "pipeline/results/vl2" / a.prefix_from / "gen.csv").drop_duplicates("event_id", keep="last").set_index("event_id").behaviour.fillna("")
        prefix_gen = {e_: str(g_.get(str(swap[e_]).split("/")[-1].replace(".npz", ""), "")) for e_ in swap}
    def second(r, z):
        if a.face_test != "own": return (m.frames(alt(a.face_test, "face", r, z)), "video")
        return second_own(r, z)
    def second_own(r, z): return (fx(r.event_id), "face") if a.rung in ("R4", "R6") else (m.frames(np.load(str(r.frames).replace("/frames/", "/frames_fixed/"))["face"]), "video") if a.rung == "R2" else (m.frames(z["body"]), "video") if a.rung == "R5" else (m.frames(z["face"]), "video")
    if a.adapter != "none":
        from peft import PeftModel
        p = R / "models/facedyn" / a.adapter; model = PeftModel.from_pretrained(model, str(p))
        sd = torch.load(p / "mm_projector.pt", map_location="cpu"); miss = model.load_state_dict(sd, strict=False); assert not miss.unexpected_keys, miss.unexpected_keys[:3]
        print(f"adapter and projector loaded from {p} ({len(sd)} projector tensors)", flush=True)
    model.eval(); eos = tok.eos_token_id
    def body(z, r):
        if a.blank_video: return np.zeros_like(z["body"])
        if a.body_test != "own": return alt(a.body_test, "body", r, z)
        return z["face"] if a.face_only else z["body"]
    def run(ids: list[int], imgs, **kw):
        t = torch.tensor([ids], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): return model(input_ids=t, attention_mask=torch.ones_like(t), images=imgs, **kw)
    files = {k: (out / f"{k}.csv").open("a", newline="") for k in ("gen", "letter", "lik")}
    wg = csv.writer(files["gen"]); wl = csv.writer(files["letter"]); wk = csv.writer(files["lik"])
    if not done:
        wg.writerow(["event_id", "text", "behaviour", "state", "seconds"]); wl.writerow(["event_id", "d_rank", "order", "p_true", "ab_mass", "a"]); wk.writerow(["event_id", "d_rank", "ll_true", "ll_dist", "a"])
    t0 = time.time(); n = 0
    for r in d.itertuples():
        if r.event_id in done: continue
        try:
            z = np.load(r.frames); imgs = [(v.to("cuda", torch.bfloat16), k) for v, k in [(m.frames(body(z, r)), "video")] + ([second(r, z)] if n_video == 2 else [])]
            tr = None if a.no_transcript else r.transcript
            if a.oh_text and a.oh_text_test != "none":
                src = str(swap[r.event_id]).split("/")[-1].replace(".npz", "") if a.oh_text_test == "swap" else r.event_id; tr = "\n".join(([tr] if tr else []) + [oh_text[src]])
            p = prompt_ids(tok, user_text(r.instruction, r.format, tr, n_video), sysmsg); ts = time.time()
            t = torch.tensor([p], device="cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(inputs=t, attention_mask=torch.ones_like(t), images=imgs, do_sample=False, max_new_tokens=90, pad_token_id=eos)
            txt = " ".join(tok.decode(g[0], skip_special_tokens=True).split()); beh, _, st = txt.partition("State:"); beh = beh.replace("Behaviour:", "").strip(); st = st.strip()
            wg.writerow([r.event_id, txt, beh, st, round(time.time() - ts, 2)])
            cs = cand[cand.event_id == r.event_id]
            if "letter" in a.modes:
                for c in cs.itertuples():
                    for order in (0, 1):
                        A, B = (r.state, c.d_text) if order == 0 else (c.d_text, r.state)
                        q = ("<video>\n" * n_video) + (INTRO_FACE if n_video == 2 else INTRO) + ("\n" + tr if tr else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only."
                        lp = run(prompt_ids(tok, q, sysmsg), imgs).logits[0, -1].float().log_softmax(-1); pa, pb = torch.logsumexp(lp[m.A], 0), torch.logsumexp(lp[m.B], 0)
                        pA = float(torch.softmax(torch.stack([pa, pb]), 0)[0]); pt = pA if order == 0 else 1 - pA
                        wl.writerow([r.event_id, c.d_rank, order, round(pt, 4), round(float(torch.exp(pa) + torch.exp(pb)), 3), int(pt > 0.5)])
            if "lik" in a.modes:
                bl = beh if a.lik_prefix == "own" else prefix_gen.get(r.event_id, "") if a.lik_prefix == "swap" else None
                pre = p + tok.encode((f"Behaviour: {bl}\nState:" if bl is not None else "State:"), add_special_tokens=False)
                def ll(text: str) -> float:
                    tt = tok.encode(" " + text, add_special_tokens=False) + [eos]; lg = run(pre + tt, imgs).logits[0].float().log_softmax(-1)
                    return float(lg[torch.arange(lg.shape[0] - len(tt) - 1, lg.shape[0] - 1), torch.tensor(tt, device="cuda")].mean())
                lt = ll(r.state)
                for c in cs.itertuples():
                    ld = ll(c.d_text); wk.writerow([r.event_id, c.d_rank, round(lt, 4), round(ld, 4), int(lt > ld)])
            n += 1
        except Exception as e:  # noqa: BLE001
            print(f"  skip {r.event_id}: {type(e).__name__}: {str(e)[:200]}", flush=True); torch.cuda.empty_cache()
        for f in files.values(): f.flush()
        if n and n % 50 == 0: print(f"  {n} events {time.time() - t0:.0f}s ({(time.time() - t0) / n:.1f} s/event) peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print(f"DONE {n} events in {time.time() - t0:.0f}s", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
