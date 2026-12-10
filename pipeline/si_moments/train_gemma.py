#!/usr/bin/env python3
"""Second backbone: LoRA instruction tuning of Gemma 4 31B-it for behaviour-and-state description, with the settings chosen for the
VideoLLaMA2 describer and not searched again: rank 8, alpha 16, dropout 0.1, learning rate 2e-4, 3 epochs, 32 moments per optimizer step,
cosine schedule with 3% warm-up, the same training and inner hold-out events (gemma_core.split) in the same order. Only the LoRA weights of
the language model are trained; the vision tower and the vision projection are frozen. One moment per forward pass (the describer: two),
with 32 passes accumulated. Loss on the target text only. A checkpoint is saved after every epoch; eval_gemma.py --select takes the epoch
with the lowest inner hold-out loss.
  --blank-video   control: the 16 frames are black                (the body-frame model has no flag)
Saves to models/facedyn/<tag>_ep<n> and models/facedyn/<tag>/train_log.json.
  train_gemma.py --tag g31body_rot0 [--blank-video] [--limit 64 --epochs 1]"""
from __future__ import annotations
import argparse, json, math, time
import numpy as np, pandas as pd
from gemma_core import R, Gemma, EOT, LORA_TARGETS, user_text, split

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--rotation", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--alpha", type=int, default=16); ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=None, help="seed of the inner hold-out split when it should differ from --seed (seed replicates on a fixed split, as train_vl2.py)"); ap.add_argument("--hold-frac", type=float, default=0.2); ap.add_argument("--val-n", type=int, default=300); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--blank-video", action="store_true")
    ap.add_argument("--no-transcript", action="store_true"); ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, slower)"); ap.add_argument("--no-save", action="store_true"); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames]; tr, val, rng = split(d, a.rotation, a.seed if a.split_seed is None else a.split_seed, a.hold_frac)
    if a.split_seed is not None: rng = np.random.default_rng(a.seed)   # the order of the training moments follows --seed, the split does not
    if a.limit: tr = tr.sample(n=min(a.limit, len(tr)), random_state=a.seed); val = val.head(32)
    steps = math.ceil(len(tr) / a.accum) * a.epochs
    print(f"rotation {a.rotation}: train {len(tr)} events ({tr.component_id.nunique()} components), inner hold-out {len(val)}, evaluation fold untouched ({int((d.fold == a.rotation).sum())} events); blank video {a.blank_video}; {steps} optimizer steps", flush=True)
    if a.dry_run: return 0
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed); g = Gemma(); model = g.model
    for p in model.parameters(): p.requires_grad = False
    if a.grad_ckpt: model.gradient_checkpointing_enable()
    pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", target_modules=LORA_TARGETS))
    lora = [p for n, p in pm.named_parameters() if p.requires_grad]; assert lora and all("lora_" in n for n, p in pm.named_parameters() if p.requires_grad)
    print(f"trainable: LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M parameters in {len(lora) // 2} modules", flush=True)
    opt = torch.optim.AdamW(lora, lr=a.lr, weight_decay=0.0); warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    def prompt(r):
        z = np.load(r.frames); fr = np.zeros_like(z["body"]) if a.blank_video else z["body"]
        return g.inputs(fr, z["times"], user_text(r.instruction, r.format, None if a.no_transcript or not r.transcript else r.transcript))
    def loss_on(r):
        p = prompt(r); t = g.enc(r.target) + [EOT]; x = g.extend(p, t); lab = torch.full_like(x["input_ids"], -100); lab[0, -len(t):] = torch.tensor(t, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16): return g.fwd(pm, x, labels=lab).loss
    @torch.no_grad()
    def val_loss():
        pm.eval(); v = [float(loss_on(r)) for r in val.head(a.val_n).itertuples()]; pm.train(); return float(np.mean(v))
    @torch.no_grad()
    def show(k=3):
        pm.eval()
        for r in val.head(k).itertuples():
            p = prompt(r); o = pm.generate(**p, do_sample=False, max_new_tokens=90)
            print("   REF:", r.target.replace("\n", " | ")[:200]); print("   GEN:", " ".join(g.tok.decode(o[0, p["input_ids"].shape[1]:], skip_special_tokens=True).split())[:260], flush=True)
        pm.train()

    out = R / "models/facedyn" / a.tag; out.mkdir(parents=True, exist_ok=True); log = []; t0 = time.time(); v0 = val_loss(); tv = time.time() - t0; log.append({"step": 0, "val_loss": v0})
    print(f"inner hold-out loss before training: {v0:.3f} ({tv / min(len(val), a.val_n):.2f} s per forward pass) peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True); pm.train(); t0 = time.time(); step = 0; seen = 0
    for ep in range(a.epochs):
        order = rng.permutation(len(tr)); run = []; rows = list(tr.itertuples())
        for i, j in enumerate(order):
            try: loss = loss_on(rows[j])
            except torch.OutOfMemoryError:   # the forward pass of one moment is repeated once with an emptied cache; no moment is dropped. An error in the backward pass is not caught, because gradients would then be counted twice
                print(f"  out of memory at {rows[j].event_id}: cache emptied, moment repeated", flush=True); torch.cuda.empty_cache(); loss = loss_on(rows[j])
            (loss / a.accum).backward()
            run.append(float(loss.detach())); seen += 1
            if (i + 1) % a.accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(lora, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 5 == 0 or step == steps:
                    el = time.time() - t0; print(f"  epoch {ep + 1} step {step}/{steps} train loss {np.mean(run[-a.accum * 5:]):.3f} lr {sched.get_last_lr()[0]:.2e} {el:.0f}s ({el / seen:.2f} s/sample) peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        t1 = time.time(); vl = val_loss(); log.append({"epoch": ep + 1, "step": step, "train_loss": float(np.mean(run)), "val_loss": vl, "seconds": time.time() - t0})
        print(f"epoch {ep + 1}: train loss {np.mean(run):.3f}, inner hold-out loss {vl:.3f} ({time.time() - t1:.0f}s)", flush=True)
        (out / "train_log.json").write_text(json.dumps({"args": vars(a), "n_train": len(tr), "n_val": len(val), "log": log}, indent=1))
        if not a.no_save: pm.save_pretrained(str(R / "models/facedyn" / f"{a.tag}_ep{ep + 1}"))
    show(); print(f"DONE {seen} samples in {time.time() - t0:.0f}s; log in {out}", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
