"""Shared Qwen2.5-Omni reader for the added experiments (run_omni.py itself stays frozen): cached-prefix encoding,
continuation logits, letter / yes-no readouts, and greedy generation. Same model, system prompt and media settings."""
from __future__ import annotations
import copy, csv
from pathlib import Path
import numpy as np, pandas as pd
from baselines_cheap import load_words, dialogue, clean  # noqa: F401
from run_omni import SYSTEM, MODEL, L_HIST, MAX_S, Q_STATE, ensure_audio  # noqa: F401
from si_root import ROOT


R = ROOT

class Events:
    """event metadata, window, transcript and header exactly as in run_omni.py"""
    def __init__(self):
        man = R / "pipeline/manifests"
        self.ce = pd.read_parquet(man / "core_events.parquet").set_index("event_id"); self.part = pd.read_parquet(man / "partition.parquet").set_index("event_id")
        self.acq = {r["file_id"]: r for r in csv.DictReader((man / "acquisition_filelist.csv").open())}
        self.tasks = {t["crop_id"]: t for t in csv.DictReader((man / "crop_tasks.csv").open())}
        self.cmap = {(r.event_id, r.role): r.crop_id for r in pd.read_csv(man / "crop_map.csv").itertuples(False)}; self.words: dict = {}
    def select(self, name: str, limit: int = 0) -> list[str]:
        p = self.part; sel = p[p.core & (p.split == "test")] if name == "test" else p[p[name]]
        e = sorted(sel.index)
        return list(np.random.default_rng(0).choice(e, size=min(limit, len(e)), replace=False)) if limit else e
    def info(self, eid: str) -> dict:
        r = self.ce.loc[eid]; w0 = float(self.tasks[self.cmap[(eid, "target")]]["w0"]); end = float(r.canon_end)
        start = max(float(r.canon_start) - L_HIST, end - MAX_S, w0); s0, s1 = float(r.canon_start) - start, end - start
        for f in (r.target_file_id, r.partner_file_id):
            if f not in self.words: self.words[f] = load_words(f, self.acq)
        _, _, dial = dialogue(self.words[r.target_file_id], self.words[r.partner_file_id], start, end)
        header = ("The target is the participant labeled TARGET (left panel when two panels are shown). "
                  f"Use only the supplied conversation evidence. The interval of interest is {s0:.1f} to {s1:.1f} seconds within this clip.")
        return {"row": r, "header": header, "transcript": "Transcript:\n" + (dial or "(no speech)"), "solo": R / "data/omni_media/solo" / f"{eid}.mp4",
                "dyad": R / "data/omni_media/dyad" / f"{eid}.mp4", "dur": max(end - start, 1.0)}

class Omni:
    def __init__(self, fps: float = 2.0, max_pixels: int = 200704):
        import torch
        from qwen_omni_utils import process_mm_info
        from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        self.torch, self.pmi, self.fps, self.max_pixels = torch, process_mm_info, fps, max_pixels
        self.proc = AutoProcessor.from_pretrained(MODEL); self.tok = self.proc.tokenizer
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
        ids = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.ids = ids; self.A, self.B = [ids(x)[0] for x in ("A", " A")], [ids(x)[0] for x in ("B", " B")]
        self.YES, self.NO = [ids(x)[0] for x in ("yes", "Yes")], [ids(x)[0] for x in ("no", "No")]
    def video(self, path) -> dict: return {"type": "video", "video": str(path), "fps": self.fps, "max_pixels": self.max_pixels}
    def _inputs(self, content, tail_text, use_audio):
        torch = self.torch
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content + [{"type": "text", "text": tail_text}]}]
        text = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        audios, images, videos = self.pmi(conv, use_audio_in_video=use_audio)
        return conv, text, audios, images, videos
    def encode_prefix(self, content: list, use_audio: bool):
        torch = self.torch
        with torch.inference_mode():
            conv, text, audios, images, videos = self._inputs(content, "@@SPLIT@@", use_audio); pre, post = text.split("@@SPLIT@@")
            inputs = self.proc(text=pre, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=use_audio).to("cuda")
            for k, v in inputs.items():
                if torch.is_tensor(v) and v.is_floating_point(): inputs[k] = v.to(self.model.dtype)
            o = self.model(**inputs, use_cache=True, use_audio_in_video=use_audio)
        return o.past_key_values, inputs["input_ids"].shape[1], post
    def last_logprobs(self, past, plen: int, text: str):
        torch = self.torch
        with torch.inference_mode():
            ids = torch.tensor([self.ids(text)], device="cuda"); n = ids.shape[1]
            o = self.model(input_ids=ids, past_key_values=copy.deepcopy(past), cache_position=torch.arange(plen, plen + n, device="cuda"), use_cache=False)
            return o.logits[0, -1].float().log_softmax(-1)
    def two_way(self, lp, g1, g2) -> tuple[float, float]:
        torch = self.torch; p1, p2 = torch.logsumexp(lp[g1], 0), torch.logsumexp(lp[g2], 0)
        return float(torch.softmax(torch.stack([p1, p2]), 0)[0]), float(torch.exp(p1) + torch.exp(p2))
    def generate(self, content: list, prompt: str, use_audio: bool, max_new_tokens: int = 60) -> str:
        torch = self.torch
        with torch.inference_mode():
            conv, text, audios, images, videos = self._inputs(content, prompt, use_audio)
            inputs = self.proc(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=use_audio).to("cuda")
            for k, v in inputs.items():
                if torch.is_tensor(v) and v.is_floating_point(): inputs[k] = v.to(self.model.dtype)
            out = self.model.generate(**inputs, use_audio_in_video=use_audio, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
