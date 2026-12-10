#!/usr/bin/env python3
"""S1.3 Position-balanced 2AFC candidate sets for the state tasks.
3P-IS (all core events): distractor = another event's 3P-IS from the SAME INTERACTION (fallback: same
person, then same condition + voice-activity state within the same split), window not overlapping,
mpnet cosine < --max-cos to every positive text of the query, DeBERTa-MNLI entailment < --max-nli in
both directions, no shared content word. Up to --k distractors per query, chosen by seed.
1P-IS (paired core events): same filters; distractor = same person's other 1P-IS, else partner's 1P-IS.
Outputs manifests/cand_2afc_3pis.parquet, cand_2afc_1pis.parquet, cand_2afc_report.json and
results/cues/2afc_judge50.csv (50 items for the author's defensibility check).
  build_2afc.py [--limit 200]"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from si_root import ROOT


R = ROOT
STOP = set("""a an the and or but if then than that this these those is are was were be been being am do does did have has had
of to in on at by for with from as into onto about over under after before during while between through without within
he she they them his her their it its him me my we our you your i not no nor so very too also just only own same such
seems seem seemed appears appear appeared looks look looked feels feel felt being get gets got participant person target
there here when where which who whom what how all any both each few more most other some still again further once""".split())

def content_words(t: str) -> set[str]:
    w = re.findall(r"[a-z]+", t.lower())
    return {x for x in w if len(x) >= 4 and x not in STOP}

def texts_of(s: str) -> list[str]:
    return [x.strip() for x in str(s or "").split("|||") if x.strip()]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-cos", type=float, default=0.6); ap.add_argument("--max-nli", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["3pis", "1pis", "both"], default="both")
    ap.add_argument("--all-paired", action="store_true", help="1P-IS: use every paired moment, not only core")
    ap.add_argument("--suffix", default="", help="output suffix for robustness sets, e.g. _p100_s43 (never overwrites the frozen sets)")
    ap.add_argument("--queries", default="", choices=["", "panel100", "panel500", "dev150"], help="build sets only for these query events (pool stays all core events)")
    a = ap.parse_args()
    man = R / "pipeline/manifests"
    ce = pd.read_parquet(man / "core_events.parquet"); part = pd.read_parquet(man / "partition.parquet").set_index("event_id")
    ce_full = ce.copy()
    ce = ce[ce.core].copy(); ce["split"] = ce.event_id.map(part.split)
    if a.limit:
        keep_int = ce.interaction_key.drop_duplicates().sample(n=a.limit, random_state=0)
        ce = ce[ce.interaction_key.isin(keep_int)]
    ce = ce.reset_index(drop=True)
    print(f"{len(ce)} core events, {ce.interaction_key.nunique()} interactions", flush=True)
    if a.dry_run:
        return 0
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=dev)
    nli_tok = AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
    nli = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-large-mnli").to(dev).eval()
    ent_idx = [i for i, l in nli.config.id2label.items() if l.lower().startswith("entail")][0]

    def entail(pairs: list[tuple[str, str]]) -> np.ndarray:
        out = []
        for b in range(0, len(pairs), 64):
            enc = nli_tok([p for p, _ in pairs[b:b + 64]], [h for _, h in pairs[b:b + 64]], return_tensors="pt",
                          padding=True, truncation=True, max_length=128).to(dev)
            with torch.no_grad():
                out.append(torch.softmax(nli(**enc).logits, -1)[:, ent_idx].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def build(col: str, pools: list[str], tag: str) -> tuple[pd.DataFrame, dict]:
        df = ce[ce[col].fillna("").str.strip() != ""].copy()
        df["texts"] = df[col].map(texts_of)
        allt = sorted({t for ts in df.texts for t in ts})
        E = st.encode(allt, batch_size=256, normalize_embeddings=True, show_progress_bar=False); ix = {t: i for i, t in enumerate(allt)}
        rng = np.random.default_rng(a.seed)
        by_int = df.groupby("interaction_key").indices; by_person = df.groupby("target_key").indices
        by_cond = df.groupby(["split", "condition", "vad_state"]).indices
        by_partner = df.groupby("partner_key").indices  # events whose TARGET is my partner (1P fallback)
        rows, cover = [], {"n_query": len(df), "n_with_1": 0, "n_with_k": 0, "pool": {}}
        recs = list(df.itertuples())
        if a.queries:
            qset = set(part.index[part[a.queries]]); recs = [q for q in recs if q.event_id in qset]; cover["n_query"] = len(recs)
        n_opt = max(12, 4 * a.k)
        for qi, q in enumerate(recs):
            qpos = [ix[t] for t in q.texts]; qwords = set().union(*[content_words(t) for t in q.texts])
            found = []
            for pool in pools:
                if len(found) >= a.k: break
                if pool == "interaction": cand = by_int.get(q.interaction_key, [])
                elif pool == "person": cand = by_person.get(q.target_key, [])
                elif pool == "partner": cand = by_partner.get(q.target_key, [])
                else: cand = by_cond.get((q.split, q.condition, q.vad_state), [])
                cand = [c for c in cand if df.index[c] != q.Index and df.split.iloc[c] == q.split
                        and df.target_file_id.iloc[c] != q.target_file_id or (df.target_file_id.iloc[c] == q.target_file_id
                        and (df.canon_end.iloc[c] + 5 <= q.canon_start or df.canon_start.iloc[c] >= q.canon_end + 5))]
                cand = [c for c in cand if df.index[c] != q.Index]
                opts = []
                for c in cand:
                    for t in df.texts.iloc[c]:
                        if t in q.texts: continue
                        cos = float(np.max(E[qpos] @ E[ix[t]]))
                        if cos >= a.max_cos or (content_words(t) & qwords): continue
                        opts.append((df.event_id.iloc[c], t, cos))
                if not opts: continue
                opts = [o for o in opts if o[1] not in {f[1] for f in found}]
                rng.shuffle(opts)
                pairs = [(p, o[1]) for o in opts[:n_opt] for p in q.texts] + [(o[1], p) for o in opts[:n_opt] for p in q.texts]
                e = entail(pairs) if pairs else np.zeros(0)
                n_t = len(q.texts)
                for j, o in enumerate(opts[:n_opt]):
                    fwd = e[j * n_t:(j + 1) * n_t]; bwd = e[len(pairs) // 2 + j * n_t: len(pairs) // 2 + (j + 1) * n_t]
                    mx = float(max(fwd.max(), bwd.max()))
                    if mx < a.max_nli:
                        found.append((o[0], o[1], o[2], mx, pool))
                        if len(found) >= a.k: break
            for r_, (deid, dtext, cos, mx, pool) in enumerate(found):
                rows.append({"event_id": q.event_id, "split": q.split, "condition": q.condition, "d_rank": r_, "d_event_id": deid,
                             "d_text": dtext, "cosine": cos, "nli_max": mx, "pool": pool, "n_pos_texts": len(q.texts),
                             "true_first": bool(rng.integers(2))})
                cover["pool"][pool] = cover["pool"].get(pool, 0) + 1
            cover["n_with_1"] += int(len(found) >= 1); cover["n_with_k"] += int(len(found) >= a.k)
            if qi % 500 == 0:
                print(f"  {tag} {qi}/{len(recs)}", flush=True)
        return pd.DataFrame(rows), cover

    if a.only in ("3pis", "both"):
        c3, r3 = build("text_3p_is", ["interaction", "person", "cond"], "3P-IS")
    else:
        c3, r3 = pd.DataFrame(columns=["event_id", "d_rank", "condition", "d_text", "cosine", "pool", "true_first"]), {"skipped": True}
    ce_all = ce
    if a.all_paired:
        ce = ce_full[ce_full.paired_1p_3p == True].copy(); ce["split"] = ce.event_id.map(part.split)  # noqa: E712
        if a.limit: ce = ce[ce.interaction_key.isin(keep_int)]
    else:
        ce = ce[ce.paired_1p_3p == True]  # noqa: E712
    if a.only in ("1pis", "both"):
        c1, r1 = build("text_1p_is", ["person", "partner"], "1P-IS"); r1["all_paired"] = bool(a.all_paired)
    else:
        c1, r1 = pd.DataFrame(columns=["event_id", "d_rank", "condition", "d_text", "cosine", "pool", "true_first"]), {"skipped": True}
    ce = ce_all
    sfx = a.suffix or ("_smoke" if a.limit else "")
    if not sfx:
        for name in (["cand_2afc_3pis.parquet"] if a.only in ("3pis", "both") else []) + (["cand_2afc_1pis.parquet"] if a.only in ("1pis", "both") else []):
            if (man / name).exists():
                raise SystemExit(f"refusing to overwrite frozen {name}; pass --suffix")
    if a.only in ("3pis", "both"): c3.to_parquet(man / f"cand_2afc_3pis{sfx}.parquet", index=False)
    if a.only in ("1pis", "both"): c1.to_parquet(man / f"cand_2afc_1pis{sfx}.parquet", index=False)
    rep = {"3P-IS": r3, "1P-IS": r1, "k": a.k, "max_cos": a.max_cos, "max_nli": a.max_nli, "seed": a.seed}
    for tag, c, r in (("3P-IS", c3, r3), ("1P-IS", c1, r1)):
        r["by_condition_with_1"] = c.drop_duplicates("event_id").condition.value_counts().to_dict()
        r["cosine_median"] = float(c.cosine.median()) if len(c) else None
        r["true_first_rate"] = float(c.true_first.mean()) if len(c) else None
    (man / f"cand_2afc_report{sfx}{'_' + a.only if a.only != 'both' else ''}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    if a.only == "1pis" or a.suffix:
        print("wrote candidate set(s) with suffix", repr(sfx)); return 0
    j = c3[c3.d_rank == 0].sample(n=min(50, (c3.d_rank == 0).sum()), random_state=0)
    j = j.merge(ce[["event_id", "text_3p_is", "text_3p_v"]], on="event_id")[["event_id", "condition", "text_3p_v", "text_3p_is", "d_text", "cosine", "pool"]]
    j["judgement"] = ""  # defensible / too_easy / ambiguous
    out = R / "pipeline/results/cues"; out.mkdir(parents=True, exist_ok=True); j.to_csv(out / f"2afc_judge50{sfx}.csv", index=False)
    print("wrote candidate sets and", out / f"2afc_judge50{sfx}.csv")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
