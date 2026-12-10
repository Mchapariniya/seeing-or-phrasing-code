#!/usr/bin/env python3
"""Diagnostic for the letter readout of the Gemma models: where does the probability of the first answer token go?
For the first --n test moments (identifier order), first distractor, both option orders, the distribution of the first token after the
letter question is computed without an adapter and with each tuned adapter given. Output: the tokens with the highest mean probability
per model, the mean mass on the option letters, and how often the more probable LETTER is the correct one (results/vl2/letter_tokens_gemma.json).
  letter_tokens_gemma.py --adapters g31blank_rot0_ep2,g31body_rot0_ep2,g31body_s43_rot0_ep2 [--n 60]"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from gemma_core import R, Gemma, INTRO

Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--adapters", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--blank", default="", help="comma list of adapters that receive black frames"); a = ap.parse_args()
    import torch
    from peft import PeftModel
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames & (d.fold == 0)].sort_values("event_id").head(a.n)
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); cand = cand[cand.d_rank == 0].set_index("event_id")
    g = Gemma(); names = a.adapters.split(","); blank = set(a.blank.split(",")) if a.blank else set()
    pm = PeftModel.from_pretrained(g.model, str(R / "models/facedyn" / names[0]), adapter_name=names[0])
    for n_ in names[1:]: pm.load_adapter(str(R / "models/facedyn" / n_), adapter_name=n_)
    pm.eval(); out = {}
    def first(model, r, black):
        z = np.load(r.frames); fr = np.zeros_like(z["body"]) if black else z["body"]; res = []
        for order in (0, 1):
            A, B = (r.state, cand.loc[r.event_id, "d_text"]) if order == 0 else (cand.loc[r.event_id, "d_text"], r.state)
            x = g.inputs(fr, z["times"], INTRO + ("\n" + r.transcript if r.transcript else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only.")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): p = g.fwd(model, x).logits[0, -1].float().softmax(-1)
            pa, pb = float(p[g.A].sum()), float(p[g.B].sum()); res.append((p.cpu(), pa + pb, float((pa > pb) == (order == 0))))
        return res
    for name in ["none"] + names:
        tot = None; mass, acc = [], []
        for r in d.itertuples():
            if r.event_id not in cand.index: continue
            if name == "none":
                with pm.disable_adapter(): rs = first(pm, r, False)
            else:
                pm.set_adapter(name); rs = first(pm, r, name in blank)
            for p, m, c in rs:
                tot = p if tot is None else tot + p; mass.append(m); acc.append(c)
        tot = tot / len(mass); top = torch.topk(tot, 12)
        out[name] = {"n_prompts": len(mass), "mass_on_letters": float(np.mean(mass)), "letter_acc": float(np.mean(acc)), "top_tokens": [[g.tok.decode([int(i)]), int(i), round(float(v), 4)] for v, i in zip(top.values, top.indices)]}
        print(name, "| mass on letters %.3f | letter accuracy %.3f |" % (out[name]["mass_on_letters"], out[name]["letter_acc"]), " ".join(f"{t!r}:{v}" for t, _, v in out[name]["top_tokens"]), flush=True)
    (R / "pipeline/results/vl2/letter_tokens_gemma.json").write_text(json.dumps(out, indent=1)); print("DONE"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
