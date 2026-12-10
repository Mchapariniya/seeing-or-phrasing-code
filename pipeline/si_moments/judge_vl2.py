#!/usr/bin/env python3
"""The evaluation measures of "Facial Dynamics in Video" (arXiv 2501.07978, Sect. 3.4, 5.2 and supplement 9) for our task, with a LOCAL judge
(Qwen2.5-7B-Instruct, greedy) in place of ChatGPT. Prompts are the paper's (event extraction, event relation classification, format
alignment) and Video-ChatGPT's (correctness, detail, context, temporal; quantitative_evaluation/evaluate_benchmark_{1..4}*.py), verbatim,
with ONE adaptation: the event prompt asks for events of "visible behaviour" instead of "facial action unit changes", because our
descriptions cover the whole person.
Per test event and per model tag:
  events   up to 10 atomic events from the generated behaviour line and from the reference behaviour text (reference events are cached)
  pairs    every (generated, reference) event pair classified as Same Meaning / Opposite Meaning / No Relation
  AutoDQ   precision = generated events with a Same-Meaning reference event / generated events; recall likewise from the reference side; F
  LCS      longest common subsequence of the two event lists (match = Same Meaning), divided by the number of generated events (Algorithm 1);
           the variants divided by the number of reference events and by the longer list are stored too
  TEM      (LCS + F) / 2
  VC       four 0-5 scores for the whole answer (behaviour + state) against the reference answer. Second adaptation: the paper's format
           alignment before scoring is NOT applied, because the local judge alters the content of the answers when rewriting them.
 in : results/vl2/<tag>/gen.csv      out: results/vl2/<tag>/judge.parquet (one row per event) and judge_raw.jsonl
  judge_vl2.py --tags r0_rot0_eval,r1g_rot0_eval [--limit 20] [--no-vc]"""
from __future__ import annotations
import argparse, ast, difflib, json, re, time
import numpy as np, pandas as pd
from analysis_common import R

MODEL = "Qwen/Qwen2.5-7B-Instruct"
EVENT_PROMPT = ("Below is a description of a video clip:\n"
                "Video Description: {caption}\n\n"
                "Extract at most 10 key events related to visible behaviour (facial actions, gaze, head, hand and body movements) from the above video description paragraph. Requirements:\n"
                "- An event must include a specific action or motion (NOT STATIC INFORMATION). DON'T repeat same events.\n"
                "- Every event is represented by a brief sentence within 10 words, with a subject, a predicate, and optionally an object, avoid unnecessary appearance descriptions.\n"
                "- Every event must be atomic, meaning that it cannot be further split into multiple events.\n"
                "- Scene cuts and camera motions are NOT events.\n"
                "- Substitute pronouns by the nouns they refer to.\n\n"
                "Please generate the response in the form of a Python dictionary string with keys \"events\". The value of \"events\" is a List(str), of which each item is an event. "
                "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
                "For example, your response should look like this: {{\"events\": [event1, event2, ...]}}")
REL_PROMPT = ("Given two lists of events. For each pair of events (one from each list), classify the relationship between the events into three classes: Same Meaning, Opposite Meaning, No Relation.\n"
              "- \"Same Meaning\" means that the first event and the second event share similar facial actions or emotions, even if not identical in overall meaning.\n"
              "- \"Opposite Meaning\" means that the first event and the second event have opposite meanings.\n"
              "- \"No Relation\" means that there is no clear relation between the first event and the second event.\n\n"
              "List 1 (Pred Events):\n{pred}\n\nList 2 (GT Events):\n{gt}\n\n"
              "Output a JSON formed as:\n{{\"event_pairs\": [\n{{\"pred_event\": \"copy an event from List 1 here\",\n\"gt_events\": [\n{{\"gt_event\": \"copy an event from List 2 here\",\n\"relationship\": \"put class name here\"}}, ... ]\n}}, ... ]}}")
ALIGN_PROMPT = ("You are an AI assistant that reformats generated text to match the reference text format while preserving the original meaning. Your task is to ensure that the 'generated_text' is aligned "
                "with the 'reference_text' in both formatting and expression style. The final output should be a single sentence, matching the style of the reference. Reference Text: {reference} Generated Text: {predicted}.")
VC = {"correct": ("You are an intelligent chatbot designed for evaluating the factual accuracy of generative outputs for video-based question-answer pairs. "
                  "Your task is to compare the predicted answer with the correct answer and determine if they are factually consistent. Here's how you can accomplish the task:"
                  "------" "##INSTRUCTIONS: "
                  "- Focus on the factual consistency between the predicted answer and the correct answer. The predicted answer should not contain any misinterpretations or misinformation.\n"
                  "- The predicted answer must be factually accurate and align with the video content.\n"
                  "- Consider synonyms or paraphrases as valid matches.\n"
                  "- Evaluate the factual accuracy of the prediction compared to the answer.",
                  "Provide your evaluation only as a factual accuracy score where the factual accuracy score is an integer value between 0 and 5, with 5 indicating the highest level of factual consistency. "
                  "Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the factual accuracy score in INTEGER, not STRING."),
      "detail": ("You are an intelligent chatbot designed for evaluating the detail orientation of generative outputs for video-based question-answer pairs. "
                 "Your task is to compare the predicted answer with the correct answer and determine its level of detail, considering both completeness and specificity. Here's how you can accomplish the task:"
                 "------" "##INSTRUCTIONS: "
                 "- Check if the predicted answer covers all major points from the video. The response should not leave out any key aspects.\n"
                 "- Evaluate whether the predicted answer includes specific details rather than just generic points. It should provide comprehensive information that is tied to specific elements of the video.\n"
                 "- Consider synonyms or paraphrases as valid matches.\n"
                 "- Provide a single evaluation score that reflects the level of detail orientation of the prediction, considering both completeness and specificity.",
                 "Provide your evaluation only as a detail orientation score where the detail orientation score is an integer value between 0 and 5, with 5 indicating the highest level of detail orientation. "
                 "Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the detail orientation score in INTEGER, not STRING."),
      "context": ("You are an intelligent chatbot designed for evaluating the contextual understanding of generative outputs for video-based question-answer pairs. "
                  "Your task is to compare the predicted answer with the correct answer and determine if the generated response aligns with the overall context of the video content. Here's how you can accomplish the task:"
                  "------" "##INSTRUCTIONS: "
                  "- Evaluate whether the predicted answer aligns with the overall context of the video content. It should not provide information that is out of context or misaligned.\n"
                  "- The predicted answer must capture the main themes and sentiments of the video.\n"
                  "- Consider synonyms or paraphrases as valid matches.\n"
                  "- Provide your evaluation of the contextual understanding of the prediction compared to the answer.",
                  "Provide your evaluation only as a contextual understanding score where the contextual understanding score is an integer value between 0 and 5, with 5 indicating the highest level of contextual understanding. "
                  "Please generate the response in the form of a Python dictionary string with keys 'score', where its value is contextual understanding score in INTEGER, not STRING."),
      "temporal": ("You are an intelligent chatbot designed for evaluating the temporal understanding of generative outputs for video-based question-answer pairs. "
                   "Your task is to compare the predicted answer with the correct answer and determine if they correctly reflect the temporal sequence of events in the video content. Here's how you can accomplish the task:"
                   "------" "##INSTRUCTIONS: "
                   "- Focus on the temporal consistency between the predicted answer and the correct answer. The predicted answer should correctly reflect the sequence of events or details as they are presented in the video content.\n"
                   "- Consider synonyms or paraphrases as valid matches, but only if the temporal order is maintained.\n"
                   "- Evaluate the temporal accuracy of the prediction compared to the answer.",
                   "Provide your evaluation only as a temporal accuracy score where the temporal accuracy score is an integer value between 0 and 5, with 5 indicating the highest level of temporal consistency. "
                   "Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the temporal accuracy score in INTEGER, not STRING.")}
VC_USER = ("Please evaluate the following video-based question-answer pair:\n\nQuestion: {question}\nCorrect Answer: {answer}\nPredicted Answer: {pred}\n\n{tail}"
           "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. For example, your response should look like this: {{''score': 4.8}}.")

def parse_events(o: str) -> list[str] | None:
    m = re.search(r"\{.*\}", o, re.S)
    if m:
        for f in (json.loads, ast.literal_eval):
            try:
                ev = f(m.group(0)).get("events")
                if isinstance(ev, list): return [str(e).strip() for e in ev if str(e).strip()][:10]
            except Exception: pass  # noqa: BLE001
    ev = re.findall(r"[\"']([^\"'\[\]{}]{3,120})[\"']\s*[,\]]", o)
    return [e.strip() for e in ev if e.strip().lower() != "events"][:10] if ev else None

def norm(s: str) -> str: return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

def closest(s: str, pool: list[str]) -> int | None:
    n = [norm(p) for p in pool]; t = norm(s)
    if t in n: return n.index(t)
    c = difflib.get_close_matches(t, n, n=1, cutoff=0.8)
    return n.index(c[0]) if c else None

def parse_relations(o: str, pred: list[str], gt: list[str]) -> np.ndarray | None:
    """matrix [pred, gt] of Same-Meaning relations ('Similar Meaning', used in the paper's own example output, counts as Same)"""
    M = np.zeros((len(pred), len(gt)), bool); found = False
    for blk in re.split(r"\"pred_event\"\s*:", o)[1:]:
        pe = re.match(r"\s*\"([^\"]*)\"", blk); i = closest(pe.group(1), pred) if pe else None
        if i is None: continue
        found = True
        for g, rel in re.findall(r"\"gt_event\"\s*:\s*\"([^\"]*)\"\s*,\s*\"relationship\"\s*:\s*\"([^\"]*)\"", blk):
            j = closest(g, gt)
            if j is not None and re.match(r"(same|similar)", rel.strip().lower()): M[i, j] = True
    return M if found else None

def lcs(M: np.ndarray) -> int:
    m, n = M.shape; L = np.zeros((m + 1, n + 1), int)
    for i in range(1, m + 1):
        for j in range(1, n + 1): L[i, j] = L[i - 1, j - 1] + 1 if M[i - 1, j - 1] else max(L[i - 1, j], L[i, j - 1])
    return int(L[m, n])

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-vc", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--judge-model", default=MODEL, help="robustness: another local judge; use with --suffix so that nothing of the main judge is overwritten")
    ap.add_argument("--suffix", default="", help="written into the output names: judge_<suffix>.parquet, _judge_ref_events_<suffix>.json")
    ap.add_argument("--subset", type=int, default=0, help="judge a fixed random subset of this many test events (seed 0), the same for every tag and judge"); a = ap.parse_args()
    assert (a.judge_model == MODEL) == (a.suffix == ""), "another judge needs --suffix, the main judge must not have one"; jx = f"_{a.suffix}" if a.suffix else ""
    data = pd.read_parquet(R / "manifests/facedyn_data.parquet").set_index("event_id"); split = pd.read_parquet(R / "manifests/facedyn_split.parquet").set_index("event_id")
    test = sorted(split.index[split.split == "test"])
    if a.subset: test = sorted(np.random.default_rng(0).choice(test, size=a.subset, replace=False).tolist())
    test = test[:a.limit] if a.limit else test
    jobs = []
    for t in a.tags.split(","):
        g = pd.read_csv(R / "results/vl2" / t / "gen.csv").drop_duplicates("event_id", keep="last").set_index("event_id"); g = g.loc[[e for e in test if e in g.index]]
        for c in ("text", "behaviour", "state"): g[c] = g[c].fillna("").astype(str)
        print(f"{t}: {len(g)} test events", flush=True); jobs.append((t, g))
    if a.dry_run: return 0
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.judge_model, padding_side="left"); model = AutoModelForCausalLM.from_pretrained(a.judge_model, dtype=torch.bfloat16).to("cuda").eval(); print("judge:", a.judge_model, flush=True)
    def ask(msgs: list[tuple[str | None, str]], max_new: int) -> list[str]:
        out = [""] * len(msgs); order = sorted(range(len(msgs)), key=lambda i: len(msgs[i][1]))
        for b in range(0, len(order), a.batch):
            ix = order[b:b + a.batch]
            texts = [tok.apply_chat_template(([{"role": "system", "content": msgs[i][0]}] if msgs[i][0] else []) + [{"role": "user", "content": msgs[i][1]}], tokenize=False, add_generation_prompt=True) for i in ix]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad(): gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            for i, o in zip(ix, tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)): out[i] = o
        return out
    ref_p = R / f"results/vl2/_judge_ref_events{jx}.json"; ref_ev = json.loads(ref_p.read_text()) if ref_p.exists() else {}
    need = [e for e in test if e not in ref_ev]
    if need:
        outs = ask([(None, EVENT_PROMPT.format(caption=data.loc[e, "behaviour"])) for e in need], 300)
        for e, o in zip(need, outs): ref_ev[e] = parse_events(o)
        if not a.limit: ref_p.write_text(json.dumps(ref_ev))
        print(f"reference events extracted for {len(need)} events; parse failures {sum(v is None for v in ref_ev.values())}; mean events {np.mean([len(v) for v in ref_ev.values() if v is not None]):.2f}", flush=True)
    for t, g in jobs:
        t0 = time.time(); ids = list(g.index); rows = {e: {"event_id": e} for e in ids}
        outs = ask([(None, EVENT_PROMPT.format(caption=g.loc[e, "behaviour"] or "(no description)")) for e in ids], 300); gen_ev = {e: parse_events(o) if g.loc[e, "behaviour"].strip() else [] for e, o in zip(ids, outs)}
        pairs = [e for e in ids if gen_ev[e] and ref_ev.get(e)]
        rel = ask([(None, REL_PROMPT.format(pred=", ".join(gen_ev[e]), gt=", ".join(ref_ev[e]))) for e in pairs], 1500); raw = {}
        for e, o in zip(pairs, rel): raw[e] = o
        for e in ids:
            ge, re_ = gen_ev[e], ref_ev.get(e); r = rows[e]; r["n_gen"] = len(ge) if ge is not None else -1; r["n_ref"] = len(re_) if re_ is not None else -1; r["rel_ok"] = True
            if ge is None or re_ is None or not re_: r.update(tp_gen=np.nan, tp_ref=np.nan); continue     # no reference events (or a parse failure): the event is not scored
            if not ge: r.update(tp_gen=0, tp_ref=0, lcs=0); continue
            M = parse_relations(raw[e], ge, re_)
            if M is None: M = np.zeros((len(ge), len(re_)), bool); r["rel_ok"] = False
            r.update(tp_gen=int(M.any(1).sum()), tp_ref=int(M.any(0).sum()), lcs=lcs(M))
        if not a.no_vc:
            ref_txt = {e: " ".join(data.loc[e, "target"].split()) for e in ids}
            # NO format alignment (paper, Sect. 5.2): with the local judge the rewriting step copies content of its format example into the answer
            # (smokes 8512834 with the event's own reference, 8512977 with a fixed training example: 3 of 4 inspected answers replaced). Raw answers are scored.
            al = [g.loc[e, "text"] or "(empty)" for e in ids]
            for k, (sysm, tail) in VC.items():
                sc = ask([(sysm, VC_USER.format(question=data.loc[e, "instruction"], answer=ref_txt[e], pred=" ".join(x.split()), tail=tail)) for e, x in zip(ids, al)], 20)
                for e, o in zip(ids, sc):
                    m = re.search(r"-?\d+(\.\d+)?", o); rows[e][f"vc_{k}"] = float(m.group(0)) if m and 0 <= float(m.group(0)) <= 5 else np.nan
        df = pd.DataFrame(list(rows.values())); sfx = jx + ("_smoke" if a.limit else ""); df.to_parquet(R / "results/vl2" / t / f"judge{sfx}.parquet", index=False)
        with (R / "results/vl2" / t / f"judge_raw{sfx}.jsonl").open("w") as f:
            for e in ids: f.write(json.dumps({"event_id": e, "gen_events": gen_ev[e], "ref_events": ref_ev.get(e), "relations": raw.get(e)}) + "\n")
        s = df[df.tp_gen.notna()]; ng = s.n_gen.clip(lower=0).sum(); nr = s.n_ref.sum(); P = s.tp_gen.sum() / max(1, ng); Rr = s.tp_ref.sum() / max(1, nr); F = 2 * P * Rr / (P + Rr) if P + Rr else 0.0
        print(f"{t}: scored {len(s)}/{len(df)} | events gen {ng / len(s):.2f} ref {nr / len(s):.2f} | AutoDQ P {P:.3f} R {Rr:.3f} F {F:.3f} | relation parse ok {df.rel_ok.mean():.3f}"
              + ("" if a.no_vc else " | VC " + " ".join(f"{k} {df[f'vc_{k}'].mean():.2f}" for k in VC)) + f" | {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True); return 0

if __name__ == "__main__":
    raise SystemExit(main())
