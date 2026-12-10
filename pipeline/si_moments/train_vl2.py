#!/usr/bin/env python3
"""FaceDyn M3: LoRA instruction tuning of VideoLLaMA2-7B-16F for behaviour-and-state description (ablation rungs R1-R3).
Settings after arXiv 2501.07978, fixed in advance: LoRA rank 64, alpha 128, 3 epochs, 16 frames, effective batch 32.
  --rung R1  body frames only          --rung R3  body frames + dynamically tracked face frames (second <video> stream)
Rotation k: evaluate fold k (never touched here); train on the other four folds minus an inner hold-out of 10% of their
dyad components, which is used only to monitor the loss and to look at a few generations.
Saves LoRA weights and the projector to models/facedyn/<tag>/. Loss is computed on the target text only.
  train_vl2.py --tag r1_rot0_smoke --rung R1 --rotation 0 --limit 64 --epochs 1 --bs 2 --accum 2"""
from __future__ import annotations
import argparse, json, math, time
import numpy as np, pandas as pd
from vl2_core import R, VL2, system_message, user_text, prompt_ids

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--rung", default="R1", choices=["R1", "R2", "R3", "R4", "R5", "R6"]); ap.add_argument("--rotation", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--proj-lr", type=float, default=2e-5); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--alpha", type=int, default=128); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-transcript", action="store_true"); ap.add_argument("--oh-text", action="store_true", help="OmniHead's labels as one line of text after the transcript (make_oh_text.py)"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save-epochs", action="store_true", help="save LoRA + projector after every epoch as models/facedyn/<tag>_ep<n>")
    # hyperparameter search (all selection on the inner hold-out; the evaluation fold is never read)
    ap.add_argument("--hold-frac", type=float, default=0.1, help="share of the training components used as inner hold-out")
    ap.add_argument("--hold-by", default="components", choices=["components", "events"])
    ap.add_argument("--train-frac", type=float, default=1.0, help="learning curve: train on this share of the training events (nested subsets from one fixed permutation; the validation set is unchanged)")
    ap.add_argument("--freeze-projector", action="store_true"); ap.add_argument("--dropout", type=float, default=0.05); ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--val-every", type=int, default=0, help="also compute the inner hold-out loss every N optimizer steps")
    ap.add_argument("--val-n", type=int, default=200); ap.add_argument("--val-letter", type=int, default=0, help="letter 2AFC on this many hold-out clips after each epoch")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--face-proj-lr", type=float, default=1e-4, help="R4: learning rate of the new face projector"); ap.add_argument("--split-seed", type=int, default=None, help="seed of the inner hold-out split when it should differ from --seed (seed replicates on a fixed split)")
    ap.add_argument("--face-only", action="store_true", help="diagnostic: the single video stream is the tracked face frames instead of the body frames"); ap.add_argument("--blank-video", action="store_true", help="control: same prompt and token layout, body frames replaced by black frames (no visual content)")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed if a.split_seed is None else a.split_seed)
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames]
    tr = d[d.fold != a.rotation]; comps = np.array(sorted(tr.component_id.unique())); hold = set(rng.choice(comps, size=max(1, int(round(len(comps) * a.hold_frac))), replace=False))
    if a.hold_by == "events":   # hold out whole components until about hold_frac of the training EVENTS are covered
        size = tr.groupby("component_id").size(); target = a.hold_frac * len(tr); hold, tot = set(), 0
        for c in rng.permutation(comps):
            if tot >= target: break
            if tot + size[c] <= 1.3 * target: hold.add(c); tot += int(size[c])
    val = tr[tr.component_id.isin(hold)]; tr = tr[~tr.component_id.isin(hold)]
    if a.train_frac < 1:   # own generator, so that neither the split nor the order of the clips of a full run changes
        perm = np.random.default_rng(20261118).permutation(len(tr)); tr = tr.iloc[np.sort(perm[:int(round(a.train_frac * len(tr)))])]
    if a.split_seed is not None: rng = np.random.default_rng(a.seed)   # the order of the training clips follows --seed, the split does not
    if a.limit: tr = tr.sample(n=min(a.limit, len(tr)), random_state=a.seed); val = val.head(32)
    n_video = 2 if a.rung in ("R2", "R3", "R4", "R5", "R6") else 1; steps = math.ceil(len(tr) / (a.bs * a.accum)) * a.epochs
    print(f"rotation {a.rotation}: train {len(tr)} events ({tr.component_id.nunique()} components), inner hold-out {len(val)} ({len(hold)} components), evaluation fold {a.rotation} untouched ({int((d.fold == a.rotation).sum())} events); rung {a.rung}; {steps} optimizer steps", flush=True)
    if a.dry_run: return 0
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed); m = VL2(); tok = m.tok; sysmsg = system_message(); model = m.model.to(torch.bfloat16)
    if a.rung in ("R4", "R6"):   # R4: FaceXFormer tokens; R6: OmniHead tokens (make_oh_features.py) through the same kind of projector
        from vl2_core import add_face_projector, FaceFeatures
        add_face_projector(model); fx = FaceFeatures("oh" if a.rung == "R6" else "fx")
    for p in model.parameters(): p.requires_grad = False
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    pm = get_peft_model(model, cfg)
    for n, p in pm.named_parameters():
        if "mm_projector" in n: p.requires_grad = not a.freeze_projector
        if "face_projector" in n: p.requires_grad = True
    lora = [p for n, p in pm.named_parameters() if p.requires_grad and "lora_" in n]; proj = [p for n, p in pm.named_parameters() if p.requires_grad and "mm_projector" in n]; facep = [p for n, p in pm.named_parameters() if p.requires_grad and "face_projector" in n]
    print(f"trainable: LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M, projector {sum(p.numel() for p in proj) / 1e6:.1f} M parameters", flush=True)
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}] + ([{"params": proj, "lr": a.proj_lr}] if proj else []) + ([{"params": facep, "lr": a.face_proj_lr}] if facep else []), weight_decay=a.weight_decay); warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    eos = tok.eos_token_id; pad = tok.pad_token_id

    oh_text = dict(pd.read_parquet(R / "pipeline/manifests/oh_text.parquet")[["event_id", "oh_text"]].itertuples(index=False)) if a.oh_text else {}
    def ctx(r):   # the text context of a moment: the transcript and, with --oh-text, the line of OmniHead labels
        parts = ([] if a.no_transcript or not r.transcript else [r.transcript]) + ([oh_text[r.event_id]] if a.oh_text else []); return "\n".join(parts) or None
    def body(z): return np.zeros_like(z["body"]) if a.blank_video else z["face"] if a.face_only else z["body"]
    def second(r, z): return (fx(r.event_id), "face") if a.rung in ("R4", "R6") else (m.frames(np.load(str(r.frames).replace("/frames/", "/frames_fixed/"))["face"]), "video") if a.rung == "R2" else (m.frames(z["body"]), "video") if a.rung == "R5" else (m.frames(z["face"]), "video")   # R5: the body frames a second time (control with the same number of visual tokens and the same prompt as R3); second stream: FaceXFormer tokens (R4) or face frames through CLIP (R3)
    def item(r):
        z = np.load(r.frames); vids = [(m.frames(body(z)), "video")] + ([second(r, z)] if n_video == 2 else [])
        p = prompt_ids(tok, user_text(r.instruction, r.format, ctx(r), n_video), sysmsg); t = tok.encode(r.target, add_special_tokens=False) + [eos]
        return p, t, vids
    def batch(rows, with_target=True):
        its = [item(r) for r in rows]; L = max(len(p) + (len(t) if with_target else 0) for p, t, _ in its)
        ids = torch.full((len(its), L), pad, dtype=torch.long); lab = torch.full((len(its), L), -100, dtype=torch.long); att = torch.zeros((len(its), L), dtype=torch.long)
        for i, (p, t, _) in enumerate(its):
            s = p + (t if with_target else []); ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
            if with_target: lab[i, len(p):len(s)] = torch.tensor(t)
        imgs = [(v.to("cuda", torch.bfloat16), k) for _, _, vs in its for v, k in vs]
        return ids.cuda(), att.cuda(), lab.cuda(), imgs
    def loss_on(rows):
        ids, att, lab, imgs = batch(rows)
        with torch.autocast("cuda", dtype=torch.bfloat16): return pm(input_ids=ids, attention_mask=att, labels=lab, images=imgs).loss
    @torch.no_grad()
    def val_loss():
        pm.eval(); v = [float(loss_on(list(val.iloc[i:i + a.bs].itertuples()))) for i in range(0, min(len(val), a.val_n), a.bs)]; pm.train(); return float(np.mean(v))
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); cand = cand[cand.d_rank == 0].set_index("event_id")
    Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"
    @torch.no_grad()
    def val_letter():
        """state 2AFC (letter readout, first distractor, both orders) on inner hold-out clips: a task-level check beside the loss"""
        from vl2_core import INTRO, INTRO_FACE
        pm.eval(); acc = []
        for r in val.head(a.val_letter).itertuples():
            if r.event_id not in cand.index: continue
            z = np.load(r.frames); imgs = [(v.to("cuda", torch.bfloat16), k) for v, k in [(m.frames(body(z)), "video")] + ([second(r, z)] if n_video == 2 else [])]
            for order in (0, 1):
                A, B = (r.state, cand.loc[r.event_id, "d_text"]) if order == 0 else (cand.loc[r.event_id, "d_text"], r.state)
                q = ("<video>\n" * n_video) + (INTRO_FACE if n_video == 2 else INTRO) + ("\n" + ctx(r) if ctx(r) else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only."
                t = torch.tensor([prompt_ids(tok, q, sysmsg)], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16): lp = pm(input_ids=t, attention_mask=torch.ones_like(t), images=imgs).logits[0, -1].float().log_softmax(-1)
                pa, pb = torch.logsumexp(lp[m.A], 0), torch.logsumexp(lp[m.B], 0); acc.append(float((pa > pb) == (order == 0)))
        pm.train(); return float(np.mean(acc)) if acc else float("nan")
    @torch.no_grad()
    def show(k=3):
        pm.eval()
        for r in val.head(k).itertuples():
            ids, att, _, imgs = batch([r], with_target=False)
            with torch.autocast("cuda", dtype=torch.bfloat16): out = pm.generate(inputs=ids, attention_mask=att, images=imgs, do_sample=False, max_new_tokens=90, pad_token_id=eos)
            print("   REF:", r.target.replace("\n", " | ")[:200]); print("   GEN:", " ".join(tok.decode(out[0], skip_special_tokens=True).split())[:260], flush=True)
        pm.train()

    out = R / "models/facedyn" / a.tag; out.mkdir(parents=True, exist_ok=True); log = []
    v0 = val_loss(); va0 = val_letter() if a.val_letter else float("nan"); log.append({"step": 0, "val_loss": v0, "val_letter": va0})
    print(f"inner hold-out loss before training: {v0:.3f}, hold-out letter 2AFC {va0:.3f}", flush=True); pm.train(); t0 = time.time(); step = 0; seen = 0
    for ep in range(a.epochs):
        order = rng.permutation(len(tr)); run = []
        for b in range(0, len(order), a.bs):
            rows = list(tr.iloc[order[b:b + a.bs]].itertuples()); loss = loss_on(rows); (loss / a.accum).backward(); run.append(float(loss)); seen += len(rows)
            if (b // a.bs + 1) % a.accum == 0 or b + a.bs >= len(order):
                torch.nn.utils.clip_grad_norm_(lora + proj + facep, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if a.val_every and step % a.val_every == 0:
                    vl = val_loss(); log.append({"step": step, "epoch_frac": round(seen / len(tr), 3), "val_loss": vl}); print(f"  step {step}: inner hold-out loss {vl:.3f} (epoch {seen / len(tr):.2f})", flush=True)
                if step % 10 == 0 or step == steps:
                    el = time.time() - t0; print(f"  epoch {ep + 1} step {step}/{steps} train loss {np.mean(run[-a.accum * 10:]):.3f} lr {sched.get_last_lr()[0]:.2e} {el:.0f}s ({el / seen:.2f} s/sample) peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        vl = val_loss(); va = val_letter() if a.val_letter else float("nan")
        log.append({"epoch": ep + 1, "step": step, "train_loss": float(np.mean(run)), "val_loss": vl, "val_letter": va, "seconds": time.time() - t0}); print(f"epoch {ep + 1}: train loss {np.mean(run):.3f}, inner hold-out loss {vl:.3f}, hold-out letter 2AFC {va:.3f}", flush=True)
        (out / "train_log.json").write_text(json.dumps({"args": vars(a), "n_train": len(tr), "n_val": len(val), "log": log}, indent=1))
        if a.save_epochs:   # a checkpoint per epoch, so the epoch can be chosen on the inner hold-out (never on the evaluation fold)
            e_out = R / "models/facedyn" / f"{a.tag}_ep{ep + 1}"; e_out.mkdir(parents=True, exist_ok=True); pm.save_pretrained(str(e_out))
            torch.save({n: p.detach().cpu() for n, p in pm.named_parameters() if "mm_projector" in n or "face_projector" in n}, e_out / "mm_projector.pt")
    show()
    if not a.no_save:
        pm.save_pretrained(str(out)); torch.save({n: p.detach().cpu() for n, p in pm.named_parameters() if "mm_projector" in n or "face_projector" in n}, out / "mm_projector.pt")
    (out / "train_log.json").write_text(json.dumps({"args": vars(a), "n_train": len(tr), "n_val": len(val), "log": log}, indent=1))
    print(f"DONE {seen} samples in {time.time() - t0:.0f}s; saved to {out}", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
