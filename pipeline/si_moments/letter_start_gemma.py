#!/usr/bin/env python3
"""Letter readout of the Gemma models with the first word of the reply written for the model ("Answer:"), on the evaluation fold (step 2 of the remedy
of 4 Dec 2026; the answer start was chosen on validation moments by the share of probability on the letters, results/vl2/letter_prefill_gemma_val.json).
Same question, candidates and both option orders as eval_gemma.py; only the answer start is added. No description is generated.
Rows are given as  <evaluation tag>:<adapter tag or none>:<1 for black frames, else 0> ; a tuned row uses the epoch with the lowest inner hold-out loss,
as eval_gemma.py --select. Output: results/vl2/<evaluation tag>/letter_ans.csv (event_id, d_rank, order, p_true, ab_mass, a). A complete file is skipped.
  letter_start_gemma.py --rows g31base_rot0_eval:none:0,g31body_s43_rot0_eval:g31body_s43_rot0:0 [--limit 8]"""
from __future__ import annotations
import argparse, csv, json, time
import numpy as np, pandas as pd
from gemma_core import R, Gemma, INTRO

Q2 = "Which option best matches an observer's interpretation of the TARGET person's internal state at the moment of interest?"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--start", default="Answer:"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    import torch
    from peft import PeftModel
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames & (d.fold == 0)].sort_values("event_id")
    if a.limit: d = d.sample(n=min(a.limit, len(d)), random_state=0).sort_values("event_id")
    cand = pd.read_parquet(R / "pipeline/manifests/cand_2afc_3pis.parquet"); g = Gemma(); st = g.enc(a.start); pm = None
    for row in a.rows.split(","):
        tag, ad, blank = row.split(":"); blank = blank == "1"; out = R / "pipeline/results/vl2" / (("smoke_" if a.limit else "") + tag); out.mkdir(parents=True, exist_ok=True); f = out / "letter_ans.csv"
        if f.exists() and len(pd.read_csv(f).event_id.unique()) >= len(d): print(tag, "complete, skipped", flush=True); continue
        if ad != "none":
            lg = json.load(open(R / "models/facedyn" / ad / "train_log.json")); ep = {e["epoch"]: e["val_loss"] for e in lg["log"] if "epoch" in e}; name = f"{ad}_ep{min(ep, key=ep.get)}"
            if pm is None: pm = PeftModel.from_pretrained(g.model, str(R / "models/facedyn" / name), adapter_name=name)
            elif name not in pm.peft_config: pm.load_adapter(str(R / "models/facedyn" / name), adapter_name=name)
            pm.set_adapter(name); pm.eval()
        else: name = "none"
        model = g.model if pm is None else pm; t0 = time.time(); n = 0
        with f.open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["event_id", "d_rank", "order", "p_true", "ab_mass", "a"])
            for r in d.itertuples():
                z = np.load(r.frames); fr = np.zeros_like(z["body"]) if blank else z["body"]; tr = r.transcript if r.transcript else None
                for c in cand[cand.event_id == r.event_id].itertuples():
                    for order in (0, 1):
                        A, B = (r.state, c.d_text) if order == 0 else (c.d_text, r.state)
                        x = g.extend(g.inputs(fr, z["times"], INTRO + ("\n" + tr if tr else "") + f"\n\n{Q2}\nA. {A}\nB. {B}\nAnswer with the letter only."), st)
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            if name == "none" and pm is not None:
                                with pm.disable_adapter(): lp = g.fwd(pm, x).logits[0, -1].float().log_softmax(-1)
                            else: lp = g.fwd(model, x).logits[0, -1].float().log_softmax(-1)
                        pa, pb = torch.logsumexp(lp[g.A], 0), torch.logsumexp(lp[g.B], 0); pA = float(torch.softmax(torch.stack([pa, pb]), 0)[0]); pt = pA if order == 0 else 1 - pA
                        w.writerow([r.event_id, c.d_rank, order, round(pt, 4), round(float(torch.exp(pa) + torch.exp(pb)), 4), int(pt > 0.5)])
                n += 1
                if n % 100 == 0 or n == 8: fh.flush(); print(f"  {tag}: {n} moments {time.time() - t0:.0f}s ({(time.time() - t0) / n:.1f} s/moment)", flush=True)
        x_ = pd.read_csv(f); print(f"DONE {tag} adapter {name} blank {blank}: {x_.event_id.nunique()} moments | letter with start {a.start!r} {x_.a.mean():.3f} | share on the letters mean {x_.ab_mass.mean():.3f} lowest {x_.ab_mass.min():.3f}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
