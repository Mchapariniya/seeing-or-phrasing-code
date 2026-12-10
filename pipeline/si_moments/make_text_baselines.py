#!/usr/bin/env python3
"""Two baselines that never see a frame and are not language models, for the description task on the fixed test set. They answer the
question how far a system gets by reproducing the observers' vocabulary alone (reviewer request: constant-template and retrieval baselines).
  retrieval  for every test moment, the reference answer of the TRAINING moment whose transcript is most similar (cosine of mpnet embeddings
             of the transcripts of the input windows; training split only);
  constant   one answer for all test moments: the training reference answer whose behaviour text is most similar on average to all other
             training behaviour texts (the medoid), i.e. the most typical observer note.
Both use the training split only (manifests/facedyn_split.parquet) and write results/vl2/<tag>/gen.csv in the format of eval_vl2.py, so that
parse_gen_cues.py, judge_vl2.py, gap_closure_vl2.py and score_vl2.py apply unchanged:
  results/vl2/base_retr_eval/gen.csv      results/vl2/base_const_eval/gen.csv
  make_text_baselines.py"""
from __future__ import annotations
import numpy as np, pandas as pd
from analysis_common import R

def main() -> int:
    from sentence_transformers import SentenceTransformer
    d = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); sp = pd.read_parquet(R / "manifests/facedyn_split.parquet").set_index("event_id").split
    tr = sorted(sp.index[sp == "train"]); te = sorted(sp.index[sp == "test"]); enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    emb = lambda texts: enc.encode([str(t) if isinstance(t, str) and t.strip() else "(no speech)" for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    Et, Ee = emb(d.loc[tr, "transcript"]), emb(d.loc[te, "transcript"]); nn = (Ee @ Et.T).argmax(1)
    Eb = emb(d.loc[tr, "behaviour"]); med = int((Eb @ Eb.T).mean(1).argmax())
    def write(tag, src):
        out = R / "results/vl2" / tag; out.mkdir(parents=True, exist_ok=True)
        g = pd.DataFrame({"event_id": te, "behaviour": [d.loc[s, "behaviour"] for s in src], "state": [d.loc[s, "state"] for s in src]})
        g["text"] = "Behaviour: " + g.behaviour + " State: " + g.state; g["seconds"] = 0.0; g["source_event"] = src
        g[["event_id", "text", "behaviour", "state", "seconds", "source_event"]].to_csv(out / "gen.csv", index=False); return g
    g = write("base_retr_eval", [tr[i] for i in nn]); c = write("base_const_eval", [tr[med]] * len(te))
    comp = d.component_id
    print(f"retrieval: {len(g)} test moments; distinct training moments used {g.source_event.nunique()}; mean transcript similarity {float((Ee @ Et.T).max(1).mean()):.3f}; "
          f"source from the same component as the test moment: {int(sum(comp[a] == comp[b] for a, b in zip(g.event_id, g.source_event)))} (must be 0)")
    print("constant answer:", c.text.iloc[0]); return 0

if __name__ == "__main__":
    raise SystemExit(main())
