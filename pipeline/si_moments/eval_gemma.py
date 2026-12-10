#!/usr/bin/env python3
"""Evaluation of the Gemma 4 31B describer on the evaluation fold: the three readouts of eval_vl2.py with the same questions, candidates and
file columns, so that parse_gen_cues.py, judge_vl2.py, gap_closure_vl2.py and score_vl2.py apply unchanged.
  gen     greedy description 'Behaviour: ... State: ...' (max 90 new tokens)
  letter  state 2AFC with the letter readout, both orders, 3 distractors
  lik     state 2AFC by likelihood: mean token log-probability of ' <state text>' + end of turn after the prompt and the model's own
          generated behaviour line, true against distractor
 --adapter none     Gemma without tuning on the same inputs (16 body frames, the describer's prompt)
 --adapter <tag>    models/facedyn/<tag> ; with --select: the epoch <tag>_ep<n> with the lowest inner hold-out loss (train_log.json; the
                    evaluation fold is never read for the choice)
 --blank-video      the 16 frames are black (for the model trained with --blank-video)
 --body-test KIND   replacement of the body frames at test time, with the rules and donors of eval_vl2.py: blank (black frames), swap (the frames of
                    another test moment from another component), person (another moment of the same person), static (the middle frame repeated),
                    shuffle (the 16 frames in a fixed random order). The time stamps given to the model stay those of the moment itself.
Outputs: results/vl2/<out-tag>/{gen.csv, letter.csv, lik.csv}
  eval_gemma.py --out-tag g31body_rot0_eval --adapter g31body_rot0 --select [--limit 8]"""
from __future__ import annotations
import argparse, csv, json, time
import numpy as np, pandas as pd
from gemma_core import R, Gemma, EOT, INTRO, user_text

Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out-tag", required=True); ap.add_argument("--adapter", default="none"); ap.add_argument("--select", action="store_true"); ap.add_argument("--rotation", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--no-transcript", action="store_true"); ap.add_argument("--modes", default="gen,letter,lik"); ap.add_argument("--blank-video", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--body-test", default="own", choices=["own", "blank", "swap", "person", "static", "shuffle"]); a = ap.parse_args()
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames & (d.fold == a.rotation)].sort_values("event_id")
    if a.limit: d = d.sample(n=min(a.limit, len(d)), random_state=0).sort_values("event_id")
    adapter = a.adapter
    if a.select:
        lg = json.load(open(R / "models/facedyn" / a.adapter / "train_log.json")); ep = {e["epoch"]: e["val_loss"] for e in lg["log"] if "epoch" in e}; best = min(ep, key=ep.get)
        adapter = f"{a.adapter}_ep{best}"; print(f"{a.adapter}: inner hold-out loss per epoch {ep} -> epoch {best}", flush=True)
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); out = R / "pipeline/results/vl2" / a.out_tag; out.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out / "gen.csv").event_id) if (out / "gen.csv").exists() and (out / "gen.csv").stat().st_size > 50 else set()
    print(f"fold {a.rotation}: {len(d)} events, {len(done)} done; adapter {adapter}; blank video {a.blank_video}; body test {a.body_test}; modes {a.modes}", flush=True)
    # replacements at test time: the donor rules of eval_vl2.py, computed on the whole evaluation fold (also under --limit), and written out with the run
    full = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); full = full[full.has_frames & (full.fold == a.rotation)].sort_values("event_id").reset_index(drop=True); n_ = len(full); swap, person = {}, {}
    for i, r_ in enumerate(full.itertuples()):   # deterministic partner half the list away, moved on until it is from another component
        j = (i + n_ // 2) % n_
        while full.component_id[j] == r_.component_id: j = (j + 1) % n_
        swap[r_.event_id] = full.frames[j]
    parts_ = full.event_id.str.split("_"); full["person_"] = parts_.str[0] + "_" + parts_.str[3]; full["inter_"] = parts_.str[0] + "_" + parts_.str[1] + "_" + parts_.str[2]; full["t0_"] = parts_.str[4].astype(float); full["t1_"] = parts_.str[5].astype(float)
    for _, g_ in full.groupby("person_"):
        g_ = g_.reset_index(drop=True); m_ = len(g_)
        for i in range(m_):
            r_ = g_.iloc[i]; order_ = [(i + k) % m_ for k in range(1, m_)]   # the next moments of the person in identifier order, circular
            oth = [j for j in order_ if g_.inter_[j] != r_.inter_] or [j for j in order_ if g_.t1_[j] + 30 <= r_.t0_ or g_.t0_[j] >= r_.t1_ + 30]
            person[r_.event_id] = (g_.event_id[oth[0]], g_.frames[oth[0]]) if oth else ("", r_.frames)
    rs = np.random.default_rng(0); perm = {e: rs.permutation(16) for e in sorted(full.event_id)}
    def body(r, z):
        k = a.body_test
        if a.blank_video or k == "blank": return np.zeros_like(z["body"])
        if k == "swap": return np.load(swap[r.event_id])["body"]
        if k == "person": return np.load(person[r.event_id][1])["body"]
        if k == "static": return np.repeat(z["body"][len(z["body"]) // 2][None], len(z["body"]), 0)
        if k == "shuffle": return z["body"][perm[r.event_id]]
        return z["body"]
    if a.body_test != "own":
        with (out / "replacement_map.csv").open("w", newline="") as fh_:
            w_ = csv.writer(fh_); w_.writerow(["event_id", "swap_partner_frames", "person_partner"])
            for e_ in sorted(d.event_id): w_.writerow([e_, str(swap.get(e_, "")).split("/")[-1].replace(".npz", ""), person.get(e_, ("",))[0]])
        print(f"body test {a.body_test}: {len(swap)} swap partners; same-person partner for {sum(1 for v in person.values() if v[0])} of {len(person)} moments", flush=True)
    if a.dry_run: return 0
    import torch
    g = Gemma(); model = g.model
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(R / "models/facedyn" / adapter)); print(f"adapter loaded from models/facedyn/{adapter}", flush=True)
    model.eval()
    def logp(x):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): return g.fwd(model, x).logits[0].float().log_softmax(-1)
    files = {k: (out / f"{k}.csv").open("a", newline="") for k in ("gen", "letter", "lik")}; wg = csv.writer(files["gen"]); wl = csv.writer(files["letter"]); wk = csv.writer(files["lik"])
    if not done:
        wg.writerow(["event_id", "text", "behaviour", "state", "seconds"]); wl.writerow(["event_id", "d_rank", "order", "p_true", "ab_mass", "a"]); wk.writerow(["event_id", "d_rank", "ll_true", "ll_dist", "a"])
    t0 = time.time(); n = 0; agree = [0, 0]
    for r in d.itertuples():
        if r.event_id in done: continue
        try:
            z = np.load(r.frames); fr = body(r, z); tr = None if a.no_transcript or not r.transcript else r.transcript
            p = g.inputs(fr, z["times"], user_text(r.instruction, r.format, tr)); ts = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): o = model.generate(**p, do_sample=False, max_new_tokens=90)
            txt = " ".join(g.tok.decode(o[0, p["input_ids"].shape[1]:], skip_special_tokens=True).split()); beh, _, st = txt.partition("State:"); beh = beh.replace("Behaviour:", "").strip(); st = st.strip()
            wg.writerow([r.event_id, txt, beh, st, round(time.time() - ts, 2)]); cs = cand[cand.event_id == r.event_id]
            if a.limit:   # smoke only: the forward pass used for the two readouts and for training (gemma_core.fwd, video features handed over) must predict the tokens that generation chose
                gi = o[0, p["input_ids"].shape[1]:].tolist(); pr = logp(g.extend(p, gi))[-len(gi) - 1:-1].argmax(-1).tolist(); agree[0] += sum(int(x == y) for x, y in zip(pr, gi)); agree[1] += len(gi)
            if "letter" in a.modes:
                for c in cs.itertuples():
                    for order in (0, 1):
                        A, B = (r.state, c.d_text) if order == 0 else (c.d_text, r.state)
                        lp = logp(g.inputs(fr, z["times"], INTRO + ("\n" + tr if tr else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only."))[-1]; pa, pb = torch.logsumexp(lp[g.A], 0), torch.logsumexp(lp[g.B], 0)
                        pA = float(torch.softmax(torch.stack([pa, pb]), 0)[0]); pt = pA if order == 0 else 1 - pA
                        wl.writerow([r.event_id, c.d_rank, order, round(pt, 4), round(float(torch.exp(pa) + torch.exp(pb)), 3), int(pt > 0.5)])
            if "lik" in a.modes:
                pre = g.extend(p, g.enc(f"Behaviour: {beh}\nState:"))
                def ll(text: str) -> float:
                    tt = g.enc(" " + text) + [EOT]; lg = logp(g.extend(pre, tt))
                    return float(lg[torch.arange(lg.shape[0] - len(tt) - 1, lg.shape[0] - 1), torch.tensor(tt, device="cuda")].mean())
                lt = ll(r.state)
                for c in cs.itertuples():
                    ld = ll(c.d_text); wk.writerow([r.event_id, c.d_rank, round(lt, 4), round(ld, 4), int(lt > ld)])
            n += 1
        except Exception as e:  # noqa: BLE001
            print(f"  skip {r.event_id}: {type(e).__name__}: {str(e)[:300]}", flush=True); torch.cuda.empty_cache()
        for f in files.values(): f.flush()
        if n and (n % 50 == 0 or n == 8): print(f"  {n} events {time.time() - t0:.0f}s ({(time.time() - t0) / n:.1f} s/event) peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    for f in files.values(): f.close()
    gg = pd.read_csv(out / "gen.csv"); lt_ = pd.read_csv(out / "letter.csv"); lk = pd.read_csv(out / "lik.csv")
    print(f"DONE {n} events in {time.time() - t0:.0f}s; two-part form kept {((gg.behaviour.fillna('') != '') & (gg.state.fillna('') != '')).mean():.3f}; letter {lt_.a.mean() if len(lt_) else float('nan'):.3f} (mass on A/B {lt_.ab_mass.mean() if len(lt_) else float('nan'):.3f}); likelihood {lk.a.mean() if len(lk) else float('nan'):.3f}", flush=True)
    if agree[1]: print(f"forward/generation agreement {agree[0] / agree[1]:.3f} ({agree[1]} tokens)", flush=True)
    for t in gg.text.head(3): print("   GEN:", str(t)[:260])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
