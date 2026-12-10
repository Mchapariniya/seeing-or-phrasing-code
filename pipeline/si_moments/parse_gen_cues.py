#!/usr/bin/env python3
"""Parse the generated behaviour lines of a FaceDyn evaluation with the frozen cue parser (same model, prompt and ontology
as parse_cues.py, which is imported and not modified), so that generated and reference descriptions are compared in the same cue space.
 in : results/vl2/<tag>/gen.csv          out: results/vl2/<tag>/gen_cues.parquet  (event_id, parse_ok, llm_<cue>, kw_<cue>)
  parse_gen_cues.py --tags r0_rot0_eval,r1_rot0_eval [--limit 20]"""
from __future__ import annotations
import argparse, time
import pandas as pd
from parse_cues import R, MODEL, SYSTEM, PROMPT, ontology_str, extract_json
from cue_ontology import CUE_KEYS, keyword_parse, clean, normalise

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=MODEL, help="alternative parser model (robustness); requires --suffix"); ap.add_argument("--suffix", default="", help="output gen_cues_<suffix>.parquet"); a = ap.parse_args()
    assert a.model == MODEL or a.suffix, "an alternative parser needs --suffix"; sfx = f"_{a.suffix}" if a.suffix else ""
    jobs = []
    for tag in a.tags.split(","):
        g = pd.read_csv(R / "pipeline/results/vl2" / tag / "gen.csv").drop_duplicates("event_id", keep="last")
        g["behaviour"] = g.behaviour.fillna("").astype(str)
        if a.limit: g = g.head(a.limit)
        print(f"{tag}: {len(g)} generations, {int((g.behaviour.str.strip() == '').sum())} with an empty behaviour line", flush=True); jobs.append((tag, g))
    if a.dry_run: return 0
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left"); model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ont = ontology_str()
    for tag, g in jobs:
        t0 = time.time(); rows = []; recs = list(g.itertuples())
        for b in range(0, len(recs), a.batch):
            batch = recs[b:b + a.batch]
            texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(ontology=ont, text=clean(r.behaviour))}],
                                             tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad(): gen = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
            for r, o in zip(batch, tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
                js = extract_json(o); ok = js is not None and isinstance(js.get("cues"), list)
                row = {"event_id": r.event_id, "parse_ok": ok, **{f"llm_{k}": False for k in CUE_KEYS}}
                kws = keyword_parse(r.behaviour); row.update({f"kw_{k}": k in kws for k in CUE_KEYS})
                for c in (js.get("cues") if ok else []) or []:
                    if not isinstance(c, dict): continue
                    key = normalise(c.get("region"), c.get("action"))
                    if key is not None and not c.get("negated") and not c.get("partner"): row[f"llm_{key}"] = True
                rows.append(row)
        df = pd.DataFrame(rows); dest = R / "pipeline/results/vl2" / tag / (f"gen_cues{sfx}_smoke.parquet" if a.limit else f"gen_cues{sfx}.parquet"); df.to_parquet(dest, index=False)
        print(f"{tag}: parsed {len(df)}, json ok {df.parse_ok.mean():.3f}, mean cues per description {df[[f'llm_{k}' for k in CUE_KEYS]].sum(1).mean():.2f}, {time.time() - t0:.0f}s -> {dest}", flush=True)
    print("DONE", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
