#!/usr/bin/env python3
"""S2.1 Cheap baselines on the 2AFC state sets (no training, gate C).
Rows (each scored as position-balanced 2AFC accuracy, chance 0.5):
  sim  mode (CPU): mpnet cosine and BM25 between the window transcript (target / partner / both) and the
                   two options; oracle-sim = cosine between the observer's 3P-V behaviour text and the options.
  llm  mode (GPU): Qwen2.5-7B-Instruct letter readout (A/B next-token probability) with evidence
                   prior (options only) | transcript | behaviour (3P-V text) | behaviour+transcript (oracle).
Both orders are scored for every (query, distractor); a = mean over the two orders.
Output: results/baselines_cheap/<mode>_<task>[_smoke].csv with one row per (event, d_rank, row, order).
  baselines_cheap.py sim [--task 3pis|1pis] [--smoke] [--limit N]
  baselines_cheap.py llm [--task 3pis|1pis] [--smoke] [--limit N] [--shard i --n-shards n]"""
from __future__ import annotations
import argparse, csv, json, math, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from si_root import ROOT


R = ROOT
Q_STATE = "Which option best describes the internal state of the target participant at this moment?"
INTRO = "Two people are having a face-to-face conversation. One of them is the target participant."

def clean(t) -> str:
    return " ".join(str(t or "").replace(" ||| ", "; ").split())

def load_words(fid: str, acq: dict) -> list[dict]:
    p = R / "data/raw" / acq[fid]["label"] / acq[fid]["split"] / "metadata/transcript" / f"{fid}.jsonl"
    out = []
    if not p.exists():
        return out
    for line in p.open():
        for w in json.loads(line).get("words", []):
            if w.get("start") is not None and w.get("end") is not None:
                out.append({"w": w["word"], "s": float(w["start"]), "e": float(w["end"])})
    return out

def dialogue(tw: list[dict], pw: list[dict], w0: float, w1: float) -> tuple[str, str, str]:
    t = " ".join(w["w"] for w in tw if w["s"] < w1 and w["e"] > w0)
    p = " ".join(w["w"] for w in pw if w["s"] < w1 and w["e"] > w0)
    items = sorted([(w["s"], "Target", w["w"]) for w in tw if w["s"] < w1 and w["e"] > w0] +
                   [(w["s"], "Partner", w["w"]) for w in pw if w["s"] < w1 and w["e"] > w0])
    lines, cur = [], None
    for _, who, w in items:
        if who != cur:
            lines.append(f"{who}: {w}"); cur = who
        else:
            lines[-1] += " " + w
    return t, p, "\n".join(lines)

def tok(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())

class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b, self.N = k1, b, len(docs)
        self.avg = sum(map(len, docs)) / max(1, len(docs)); self.df = Counter(t for d in docs for t in set(d))
    def score(self, q: list[str], d: list[str]) -> float:
        tf = Counter(d); s = 0.0
        for t in q:
            if t not in tf: continue
            idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
            s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
        return s

def load_sets(a):
    sfx = "_smoke" if a.smoke else ""
    cand = pd.read_parquet(R / f"pipeline/manifests/cand_2afc_{a.task}{sfx}.parquet")
    ce = pd.read_parquet(R / "pipeline/manifests/core_events.parquet").set_index("event_id")
    col = "text_3p_is" if a.task == "3pis" else "text_1p_is"
    cand["true_text"] = cand.event_id.map(lambda e: clean(ce.loc[e, col]))
    cand["text_3p_v"] = cand.event_id.map(lambda e: clean(ce.loc[e, "text_3p_v"]))
    for c in ("target_file_id", "partner_file_id", "canon_start", "canon_end", "condition", "component_id", "vad_state"):
        cand[c] = cand.event_id.map(ce[c])
    if a.limit:
        keep = cand.event_id.drop_duplicates().head(a.limit); cand = cand[cand.event_id.isin(keep)]
    if a.n_shards > 1:
        ev = sorted(cand.event_id.unique()); cand = cand[cand.event_id.isin(ev[a.shard::a.n_shards])]
    acq = {r["file_id"]: r for r in csv.DictReader((R / "pipeline/manifests/acquisition_filelist.csv").open())}
    words: dict[str, list] = {}
    tr = []
    for r in cand.drop_duplicates("event_id").itertuples():
        for f in (r.target_file_id, r.partner_file_id):
            if f not in words: words[f] = load_words(f, acq)
        w0 = max(0.0, r.canon_start - 5.0); t, p, d = dialogue(words[r.target_file_id], words[r.partner_file_id], w0, r.canon_end)
        tr.append({"event_id": r.event_id, "t_words": t, "p_words": p, "dialogue": d})
    cand = cand.merge(pd.DataFrame(tr), on="event_id")
    return cand

def sim_mode(a) -> int:
    import torch
    from sentence_transformers import SentenceTransformer
    cand = load_sets(a)
    st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda" if torch.cuda.is_available() else "cpu")
    texts = sorted(set(cand.true_text) | set(cand.d_text) | set(cand.t_words) | set(cand.p_words) | set(cand.dialogue) | set(cand.text_3p_v))
    E = dict(zip(texts, st.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)))
    bm = BM25([tok(t) for t in set(cand.true_text) | set(cand.d_text)])
    rows = []
    for r in cand.itertuples():
        for row, q in (("sim_target", r.t_words), ("sim_partner", r.p_words), ("sim_both", r.dialogue), ("sim_oracle_3pv", r.text_3p_v)):
            if not q.strip():
                rows.append({"event_id": r.event_id, "d_rank": r.d_rank, "row": row, "a": np.nan}); continue
            st_, sd = float(E[q] @ E[r.true_text]), float(E[q] @ E[r.d_text])
            rows.append({"event_id": r.event_id, "d_rank": r.d_rank, "row": row, "a": 1.0 if st_ > sd else 0.5 if st_ == sd else 0.0})
        for row, q in (("bm25_both", r.dialogue), ("bm25_oracle_3pv", r.text_3p_v)):
            st_, sd = bm.score(tok(q), tok(r.true_text)), bm.score(tok(q), tok(r.d_text))
            rows.append({"event_id": r.event_id, "d_rank": r.d_rank, "row": row, "a": 1.0 if st_ > sd else 0.5 if st_ == sd else 0.0})
    df = pd.DataFrame(rows).merge(cand[["event_id", "d_rank", "condition", "component_id", "vad_state"]], on=["event_id", "d_rank"])
    out = R / "pipeline/results/baselines_cheap"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"sim_{a.task}{'_smoke' if a.smoke else ''}.csv", index=False)
    report(df); return 0

def llm_mode(a) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cand = load_sets(a)
    out = R / "pipeline/results/baselines_cheap"; out.mkdir(parents=True, exist_ok=True)
    dest = out / f"llm_{a.task}{'_smoke' if a.smoke else ''}_shard{a.shard}.csv"
    done = set()
    if dest.exists():
        done = {(r.event_id, int(r.d_rank)) for r in pd.read_csv(dest).itertuples()}
    cand = cand[[(e, int(d)) not in done for e, d in zip(cand.event_id, cand.d_rank)]]
    print(f"{len(cand)} (event, distractor) pairs to score, {len(done)} done", flush=True)
    if a.dry_run or not len(cand):
        return 0
    name = "Qwen/Qwen2.5-7B-Instruct"
    tk = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
    ids = [tk.encode(x, add_special_tokens=False)[0] for x in ("A", "B", " A", " B")]
    rows, t0 = [], time.time()
    with dest.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "d_rank", "row", "order", "p_true", "a", "condition", "component_id", "vad_state"])
        if dest.stat().st_size == 0: w.writeheader()
        for i, r in enumerate(cand.itertuples()):
            for row in ("prior", "transcript", "behaviour", "behaviour+transcript"):
                ev = []
                if "behaviour" in row: ev.append(f"Observed behaviour of the target: {r.text_3p_v}")
                if "transcript" in row: ev.append("Dialogue in the last seconds:\n" + (r.dialogue or "(no speech)"))
                a_vals = []
                for order in (0, 1):
                    A, B = (r.true_text, r.d_text) if order == 0 else (r.d_text, r.true_text)
                    user = INTRO + ("\n" + "\n".join(ev) if ev else "") + f"\n\n{Q_STATE}\nA. {A}\nB. {B}\nAnswer with the letter only."
                    msgs = [{"role": "user", "content": user}]
                    prompt = tk.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                    enc = tk(prompt, return_tensors="pt").to("cuda")
                    with torch.no_grad():
                        lg = model(**enc).logits[0, -1].float()
                    pa = torch.logsumexp(lg[[ids[0], ids[2]]], 0); pb = torch.logsumexp(lg[[ids[1], ids[3]]], 0)
                    p_true = float(torch.softmax(torch.stack([pa, pb]), 0)[order])
                    a_vals.append(1.0 if p_true > 0.5 else 0.0)
                    rows.append({"event_id": r.event_id, "d_rank": r.d_rank, "row": row, "order": order, "p_true": round(p_true, 4),
                                 "a": a_vals[-1], "condition": r.condition, "component_id": r.component_id, "vad_state": r.vad_state})
                    w.writerow(rows[-1])
            if i % 50 == 0:
                f.flush(); print(f"  {i}/{len(cand)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    print(f"DONE {len(cand)} pairs in {time.time() - t0:.0f}s ({(time.time() - t0) / max(1, len(cand)) / 8:.2f} s per request)")
    report(df); return 0

def report(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["a"])
    g = d.groupby(["event_id", "d_rank", "row", "condition"]).a.mean().reset_index()  # mean over orders
    t = g.groupby(["row", "condition"]).a.mean().unstack()
    t["all"] = g.groupby("row").a.mean(); t["n_pairs"] = g.groupby("row").size()
    pd.set_option("display.width", 200); print("\n2AFC accuracy (chance 0.5), mean over orders and distractors:\n", t.round(3).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim", "llm"]); ap.add_argument("--task", default="3pis", choices=["3pis", "1pis"])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args(); sys.exit(sim_mode(a) if a.mode == "sim" else llm_mode(a))
