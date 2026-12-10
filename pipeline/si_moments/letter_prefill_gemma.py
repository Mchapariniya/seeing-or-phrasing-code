#!/usr/bin/env python3
"""Remedy for the letter readout of the tuned Gemma models (4 Dec 2026): the first words of the model's reply are written for it, so that the next
token has to be an option letter. This script only asks whether the remedy works, on VALIDATION moments (the inner hold-out of the training split,
seed 42; the evaluation fold is not read): for the first --n validation moments in identifier order, first distractor, both option orders, it gives,
for every answer start and every model, the share of the next-token probability on the two letters and the tokens with the highest probability.
The answer start is to be chosen by that share and not by the accuracy. Output: results/vl2/letter_prefill_gemma_val.json
  letter_prefill_gemma.py --adapters g31body_rot0_ep2,g31body_s43_rot0_ep2,g31body_s44_rot0_ep2 [--n 60] [--starts "|Answer:|The best option is|Option"]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from gemma_core import R, Gemma, INTRO, split

Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--adapters", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--starts", default="|Answer:|The best option is|Option"); ap.add_argument("--hold-frac", type=float, default=0.2)
    ap.add_argument("--blank", default="", help="comma list of adapters that receive black frames"); a = ap.parse_args()
    import torch
    from peft import PeftModel
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames]; _, val, _ = split(d, 0, 42, a.hold_frac); assert not (val.fold == 0).any()
    val = val.sort_values("event_id").head(a.n); print(f"validation moments: {len(val)} (none from the evaluation fold)", flush=True)
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); cand = cand[cand.d_rank == 0].set_index("event_id")
    g = Gemma(); names = a.adapters.split(","); blank = set(a.blank.split(",")) if a.blank else set(); starts = a.starts.split("|")
    pm = PeftModel.from_pretrained(g.model, str(R / "models/facedyn" / names[0]), adapter_name=names[0])
    for n_ in names[1:]: pm.load_adapter(str(R / "models/facedyn" / n_), adapter_name=n_)
    pm.eval(); out = {}
    def first(model, r, black, start):
        z = np.load(r.frames); fr = np.zeros_like(z["body"]) if black else z["body"]; res = []
        for order in (0, 1):
            A, B = (r.state, cand.loc[r.event_id, "d_text"]) if order == 0 else (cand.loc[r.event_id, "d_text"], r.state)
            x = g.inputs(fr, z["times"], INTRO + ("\n" + r.transcript if r.transcript else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only.")
            if start: x = g.extend(x, g.enc(start))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): p = g.fwd(model, x).logits[0, -1].float().softmax(-1)
            pa, pb = float(p[g.A].sum()), float(p[g.B].sum()); res.append((p.cpu(), pa + pb, float((pa > pb) == (order == 0))))
        return res
    for name in ["none"] + names:
        for start in starts:
            tot = None; mass, acc = [], []
            for r in val.itertuples():
                if r.event_id not in cand.index: continue
                if name == "none":
                    with pm.disable_adapter(): rs = first(pm, r, False, start)
                else:
                    pm.set_adapter(name); rs = first(pm, r, name in blank, start)
                for p_, m, c in rs:
                    tot = p_ if tot is None else tot + p_; mass.append(m); acc.append(c)
            tot = tot / len(mass); top = torch.topk(tot, 6)
            out[f"{name} | {start!r}"] = {"n_prompts": len(mass), "mass_on_letters": float(np.mean(mass)), "min_mass": float(np.min(mass)), "letter_acc": float(np.mean(acc)), "top_tokens": [[g.tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)]}
            o = out[f"{name} | {start!r}"]; print(f"{name:22s} start {start!r:22s} | mass on letters {o['mass_on_letters']:.3f} (lowest {o['min_mass']:.3f}) |", " ".join(f"{t!r}:{v}" for t, v in o["top_tokens"]), flush=True)
    (R / "pipeline/results/vl2/letter_prefill_gemma_val.json").write_text(json.dumps(out, indent=1)); print("DONE"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
