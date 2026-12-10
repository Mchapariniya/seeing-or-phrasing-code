#!/usr/bin/env python3
"""S1.1 Parse every 3P-V text into the closed cue ontology with a frozen open LLM
(Qwen2.5-7B-Instruct, greedy, JSON). Output: results/cues/parse_shard<k>.jsonl (one line per
event: event_id, raw, cues=[{region, action, modifier, negated, partner, inferential}], ok)
and, with `merge`, manifests/cues_3pv.parquet with one binary column per cue for the LLM parse
(llm_<cue>) and for the keyword parse (kw_<cue>), plus inferential flags.
  parse_cues.py run --shard 0 --n-shards 2 [--limit 20]
  parse_cues.py merge"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import pandas as pd
from cue_ontology import ONTOLOGY, CUE_KEYS, keyword_parse, clean, normalise
from si_root import ROOT


R = ROOT
MODEL = "Qwen/Qwen2.5-7B-Instruct"
SYSTEM = "You are a careful annotator of nonverbal behaviour. You output only JSON."
PROMPT = """Below is a description of a person's visible behaviour during a moment of a two-person conversation, written by a human observer about the TARGET participant.

Extract every visible behaviour of the TARGET as a list of cues from this closed ontology (region -> action):
{ontology}

Rules:
- "region" MUST be one of: head, brows, eyes, mouth, hands, posture. Shoulders, torso, breathing and sitting belong to "posture"; arms belong to "hands"; eyebrows/forehead belong to "brows".
- "action" MUST be one of the listed actions for that region, or "other".
- hands/self_touch = any hand placed on or touching the person's OWN body: face, chin, cheek, head, hair, neck, chest, heart, belly, knee. hands/clasp = the two hands holding, folding, clasping or clenching EACH OTHER. "hand near the belly" or "hands on the head" is self_touch, not clasp.
- Turning the head to look somewhere is eyes/look_away (or eyes/look_at_partner), not head/tilt. head/tilt is only a sideways or forward tilt.
- hands/gesture = moving, waving, raising or spreading the hands or arms while talking or reacting; hands/fidget = small restless repetitive movements (tapping, picking, rubbing fingers). "moved their arms" is gesture.
- Shoulders tensed, raised, dropped or slumped = posture/shift. Lean back only when the text says lean/sit back.
- Staring or looking at the other person = eyes/look_at_partner. Pouting or pursing = mouth/lip_press.
- One cue per (region, action). Do not add a cue the text does not state.
- "negated": true if the text says the behaviour did NOT happen.
- "partner": true if the behaviour belongs to the other person, not the target.
- "inferential": true if the phrase names a mental state rather than a visible movement ("nervously", "looked confused"). Pure state words with no movement are not cues.
- "modifier": a short string for intensity, repetition or direction if stated, else null.

Examples:
Text: "<the observer's behaviour note of moment V00_S1259_I00001228_P0825A_367.000_368.000: restored from the dataset by steps/restore_note.py>"
{{"cues": [{{"region": "hands", "action": "self_touch", "modifier": "both hands on head", "negated": false, "partner": false, "inferential": false}}, {{"region": "eyes", "action": "widen", "modifier": null, "negated": false, "partner": false, "inferential": false}}, {{"region": "posture", "action": "sigh_breathe", "modifier": null, "negated": false, "partner": false, "inferential": false}}]}}
Text: "They shrugged their shoulders, looked to the right and clasped the hands while the partner laughed"
{{"cues": [{{"region": "posture", "action": "shrug", "modifier": null, "negated": false, "partner": false, "inferential": false}}, {{"region": "eyes", "action": "look_away", "modifier": "to the right", "negated": false, "partner": false, "inferential": false}}, {{"region": "hands", "action": "clasp", "modifier": null, "negated": false, "partner": false, "inferential": false}}, {{"region": "mouth", "action": "laugh", "modifier": null, "negated": false, "partner": true, "inferential": false}}]}}
Text: "The participant nervously stretched the mouth and did not smile"
{{"cues": [{{"region": "mouth", "action": "grimace", "modifier": "nervously", "negated": false, "partner": false, "inferential": true}}, {{"region": "mouth", "action": "smile", "modifier": null, "negated": true, "partner": false, "inferential": false}}]}}

Text: "{text}"

Answer with JSON only, exactly of the form {{"cues": [{{"region": "...", "action": "...", "modifier": null, "negated": false, "partner": false, "inferential": false}}]}}"""

def ontology_str() -> str:
    return "\n".join(f"- {r}: {', '.join(a)}, other" for r, a in ONTOLOGY.items())

def extract_json(s: str) -> dict | None:
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None

def run(a) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mt = pd.read_parquet(R / "pipeline/manifests/moment_table.parquet")
    mt = mt[mt.text_3p_v.fillna("").str.strip() != ""].sort_values("event_id").reset_index(drop=True)
    mt = mt.iloc[a.shard::a.n_shards]
    if a.limit:
        mt = mt.sample(n=min(a.limit, len(mt)), random_state=0)
    out = R / ("pipeline/results/cues" + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    dest = out / (f"parse_smoke_shard{a.shard}.jsonl" if a.limit else f"parse_shard{a.shard}.jsonl")
    done = set()
    if dest.exists():
        done = {json.loads(l)["event_id"] for l in dest.open() if l.strip()}
    todo = mt[~mt.event_id.isin(done)]
    print(f"shard {a.shard}/{a.n_shards}: {len(mt)} texts, {len(done)} done, {len(todo)} to do", flush=True)
    if a.dry_run or len(todo) == 0:
        for r in todo.head(3).itertuples():
            print(r.event_id, "|", clean(r.text_3p_v))
        return 0
    assert a.model == MODEL or a.tag, "an alternative model needs --tag"
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ont = ontology_str()
    t0, n_ok = time.time(), 0
    rows = list(todo.itertuples())
    with dest.open("a") as f:
        for b in range(0, len(rows), a.batch):
            batch = rows[b:b + a.batch]
            msgs = [[{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": PROMPT.format(ontology=ont, text=clean(r.text_3p_v))}] for r in batch]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            outs = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for r, o in zip(batch, outs):
                js = extract_json(o)
                ok = js is not None and isinstance(js.get("cues"), list)
                n_ok += int(ok)
                f.write(json.dumps({"event_id": r.event_id, "raw": clean(r.text_3p_v), "cues": js.get("cues") if ok else None,
                                    "ok": ok, "model_output": o if not ok or a.limit else None}) + "\n")
            f.flush()
            if (b // a.batch) % 20 == 0:
                print(f"  {b + len(batch)}/{len(rows)} ok={n_ok} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {len(rows)} texts, json ok {n_ok} ({n_ok / max(1, len(rows)):.3f}) in {time.time() - t0:.0f}s", flush=True)
    return 0

def merge(a) -> int:
    out = R / ("pipeline/results/cues" + (f"_{a.tag}" if a.tag else ""))
    recs = [json.loads(l) for p in sorted(out.glob("parse_shard*.jsonl")) for l in p.open() if l.strip()]
    df = pd.DataFrame(recs).drop_duplicates("event_id", keep="last").set_index("event_id")
    mt = pd.read_parquet(R / "pipeline/manifests/moment_table.parquet").set_index("event_id")
    rows = []
    for eid, r in mt.iterrows():
        row = {"event_id": eid, "parse_ok": bool(df.ok.get(eid, False)), "n_inferential": 0, "n_partner": 0, "n_other": 0}
        for k in CUE_KEYS:
            row[f"llm_{k}"] = False
        kws = keyword_parse(r.text_3p_v)
        for k in CUE_KEYS:
            row[f"kw_{k}"] = k in kws
        cues = df.cues.get(eid) if eid in df.index else None
        for c in (cues or []):
            if not isinstance(c, dict):
                continue
            key = normalise(c.get("region"), c.get("action"))
            row["n_unmapped"] = row.get("n_unmapped", 0) + int(key is None)
            row["n_inferential"] += int(bool(c.get("inferential")))
            row["n_partner"] += int(bool(c.get("partner")))
            if c.get("action") == "other":
                row["n_other"] += 1
            if key is not None and not c.get("negated") and not c.get("partner"):
                row[f"llm_{key}"] = True
        rows.append(row)
    cm = pd.DataFrame(rows)
    dest = R / "pipeline/manifests" / (f"cues_3pv_{a.tag}.parquet" if a.tag else "cues_3pv.parquet")
    if not a.tag and dest.exists():
        raise SystemExit("refusing to overwrite the frozen cues_3pv.parquet; pass --tag")
    cm.to_parquet(dest, index=False)
    print("events", len(cm), "parse ok", int(cm.parse_ok.sum()))
    llm = cm[[c for c in cm if c.startswith("llm_")]].sum().sort_values(ascending=False)
    kw = cm[[c for c in cm if c.startswith("kw_")]].sum()
    tab = pd.DataFrame({"llm": llm.values, "kw": [kw.get("kw_" + i[4:], 0) for i in llm.index]}, index=[i[4:] for i in llm.index])
    print(tab.to_string())
    return 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "merge"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--model", default=MODEL, help="alternative parser model (robustness); requires --tag")
    ap.add_argument("--tag", default="", help="output tag for an alternative parser: results/cues_<tag>/ and manifests/cues_3pv_<tag>.parquet")
    a = ap.parse_args()
    sys.exit(run(a) if a.mode == "run" else merge(a))
