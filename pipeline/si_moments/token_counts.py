#!/usr/bin/env python3
"""How many tokens each part of the describer's input has (for the architecture figure). Nothing is run on a GPU and no model weights are loaded:
  --part vl2    (env_vl2)   visual tokens of one 16-frame stream = output length of the model's own connector (built from the released config, narrow
                            width) on 16 x 576 patch features; text tokens = the model's tokenizer on the text part of the prompt (opening sentence,
                            transcript, instruction, answer form) for every moment with frames; label line of OmniHead separately
  --part gemma  (env_vllm)  video tokens that Gemma's own processor places in the prompt for the 16 body frames of one moment, and its text tokens
Results are merged into results/vl2/token_counts.json."""
from __future__ import annotations
import argparse, glob, json, sys, types
import numpy as np, pandas as pd
from pathlib import Path
from si_root import ROOT

R = ROOT; OUT = R / "pipeline/results/vl2/token_counts.json"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["vl2", "gemma"]); a = ap.parse_args()
    res = json.load(open(OUT)) if OUT.exists() else {}
    d = pd.read_parquet(R / "pipeline/manifests/facedyn_data.parquet"); d = d[d.has_frames].sort_values("event_id")
    if a.part == "vl2":
        import torch
        sys.path.insert(0, str(R / "code/videollama2_src/VideoLLaMA2-main"))
        from videollama2.model.projector import build_vision_projector
        from transformers import AutoTokenizer
        path = sorted(glob.glob(str(R / "models/hf/hub/models--DAMO-NLP-SG--VideoLLaMA2-7B-16F/snapshots/*")))[-1]; cfg = json.load(open(path + "/config.json"))
        p = build_vision_projector(types.SimpleNamespace(mm_projector_type=cfg["mm_projector_type"], mm_hidden_size=cfg.get("mm_hidden_size", 1024), hidden_size=64))
        with torch.no_grad(): n_vis = int(p(torch.zeros(1, cfg["num_frames"], 576, cfg.get("mm_hidden_size", 1024))).shape[1])
        tok = AutoTokenizer.from_pretrained(path, use_fast=False)
        from vl2_core import INTRO
        text = [len(tok.encode(INTRO + ("\n" + r.transcript if r.transcript else "") + "\n\n" + r.instruction + "\n" + r.format, add_special_tokens=False)) for r in d.itertuples()]
        oh = pd.read_parquet(R / "pipeline/manifests/oh_text.parquet"); lab = [len(tok.encode(t, add_special_tokens=False)) for t in oh.oh_text if isinstance(t, str) and t]
        res["vl2"] = {"connector": cfg["mm_projector_type"], "frames": cfg["num_frames"], "visual_tokens_per_stream": n_vis, "text_tokens_median": int(np.median(text)), "text_tokens_p10": int(np.percentile(text, 10)), "text_tokens_p90": int(np.percentile(text, 90)),
                      "label_line_tokens_median": int(np.median(lab)), "n_moments": len(text)}
    else:
        from gemma_core import NAME, user_text
        from transformers import AutoProcessor
        from transformers.video_utils import VideoMetadata
        from PIL import Image
        proc = AutoProcessor.from_pretrained(NAME); nv, nt, vt = [], [], []
        for r in d.head(40).itertuples():
            z = np.load(r.frames); fr = [Image.fromarray(f) for f in z["body"]]; t = z["times"]; fps = (len(fr) - 1) / max(float(t[-1] - t[0]), 1e-3)
            md = VideoMetadata(total_num_frames=len(fr), fps=fps, duration=len(fr) / fps, frames_indices=list(range(len(fr))))
            msg = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": user_text(r.instruction, r.format, r.transcript or None)}]}]
            inp = proc.apply_chat_template(msg, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False, processor_kwargs={"do_sample_frames": False, "video_metadata": md})
            vt.append(int((inp["mm_token_type_ids"][0] != 0).sum())); ids = inp["input_ids"][0]; n_text = len(proc.tokenizer.encode(user_text(r.instruction, r.format, r.transcript or None), add_special_tokens=False)); nv.append(int(len(ids) - n_text)); nt.append(n_text)
        res["gemma"] = {"moments": len(nv), "video_tokens_median": int(np.median(vt)), "video_tokens_min": int(min(vt)), "video_tokens_max": int(max(vt)), "non_text_tokens_median": int(np.median(nv)), "non_text_tokens_min": int(min(nv)), "non_text_tokens_max": int(max(nv)), "text_tokens_median_of_these": int(np.median(nt)),
                        "soft_tokens_per_frame": int(inp["num_soft_tokens_per_video"][0][0]) if "num_soft_tokens_per_video" in inp else None, "keys": sorted(inp.keys())}
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps(res[a.part], indent=1)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
