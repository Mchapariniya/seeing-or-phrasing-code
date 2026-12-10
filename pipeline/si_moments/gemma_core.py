"""Second backbone for the describer: Google Gemma 4 31B-it (Apache 2.0; plain transformers, environment env_vllm + env_vllm_extra for peft).
The inputs are those of the VideoLLaMA2 describer, so that the two backbones are compared on the same evidence: the 16 body frames of
frames/<event>.npz (the model's own video preprocessing, about 66 tokens per frame), the same introduction sentence, transcript,
instruction and answer form (vl2_core.user_text without the '<video>' marker, which Gemma's chat template places itself). The frame times
of the file give the frame rate, so that the time stamps which the template writes before every frame are the real ones.
The answer starts after Gemma's generation prompt with thinking switched off ('<|turn>model\\n<|channel>thought\\n<channel|>'), in training
and at test time alike; the target ends with the end-of-turn token."""
from __future__ import annotations
import numpy as np
from vl2_core import R, INTRO

NAME = "google/gemma-4-31B-it"; EOT = 106   # '<turn|>'
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"   # the same module set as for VideoLLaMA2; the vision tower and the vision projection stay frozen

def user_text(instruction: str, fmt: str, transcript: str | None) -> str:
    return INTRO + ("\n" + transcript if transcript else "") + "\n\n" + instruction + "\n" + fmt

class Gemma:
    def __init__(self):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        from transformers.video_utils import VideoMetadata
        self.torch, self.Image, self.VideoMetadata = torch, Image, VideoMetadata
        self.proc = AutoProcessor.from_pretrained(NAME); self.tok = self.proc.tokenizer
        self.model = AutoModelForMultimodalLM.from_pretrained(NAME, dtype=torch.bfloat16).to("cuda").eval()
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.A = sorted({enc("A")[-1], enc(" A")[-1]}); self.B = sorted({enc("B")[-1], enc(" B")[-1]})
    def enc(self, s: str) -> list[int]: return self.tok.encode(s, add_special_tokens=False)
    def inputs(self, frames: np.ndarray, times: np.ndarray, text: str) -> dict:
        """uint8 RGB frames [T,H,W,3] with their times in seconds and the user text -> model inputs on the GPU, ending with the generation prompt"""
        torch = self.torch; fr = [self.Image.fromarray(f) for f in frames]; fps = (len(fr) - 1) / max(float(times[-1] - times[0]), 1e-3)
        md = self.VideoMetadata(total_num_frames=len(fr), fps=fps, duration=len(fr) / fps, frames_indices=list(range(len(fr))))
        msg = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": text}]}]
        inp = self.proc.apply_chat_template(msg, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False, processor_kwargs={"do_sample_frames": False, "video_metadata": md}).to("cuda")
        return {k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inp.items()}
    def fwd(self, model, x: dict, **kw):
        """forward pass on inputs of `inputs` / `extend`. The video features are computed here and handed over: in transformers 5.19.0 the
        model's own forward calls get_video_features without the frame counts and stops ('num_frames_per_video is required'; smoke 8868195).
        The vision tower is frozen, so no gradient is needed through it."""
        skip = ("pixel_values_videos", "video_position_ids", "num_frames_per_video")
        with self.torch.no_grad(): feat = self.model.model.get_video_features(x["pixel_values_videos"], x["video_position_ids"], num_frames_per_video=x["num_frames_per_video"], return_dict=True)
        return model(**{k: v for k, v in x.items() if k not in skip}, mm_encoder_outputs={"video": feat}, **kw)
    def extend(self, inp: dict, ids: list[int]) -> dict:
        """the same inputs with further text tokens appended (target text, candidate text)"""
        torch = self.torch; out = dict(inp); n = len(ids)
        out["input_ids"] = torch.cat([inp["input_ids"], torch.tensor([ids], device="cuda")], 1); out["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones((1, n), dtype=inp["attention_mask"].dtype, device="cuda")], 1)
        if "mm_token_type_ids" in inp: out["mm_token_type_ids"] = torch.cat([inp["mm_token_type_ids"], torch.zeros((1, n), dtype=inp["mm_token_type_ids"].dtype, device="cuda")], 1)
        return out

def split(d, rotation: int, seed: int, hold_frac: float):
    """the training and inner hold-out events of train_vl2.py with --hold-by events (the same generator calls in the same order, so the same events
    and, with the returned generator, the same order of the training events)"""
    rng = np.random.default_rng(seed); tr = d[d.fold != rotation]; comps = np.array(sorted(tr.component_id.unique())); rng.choice(comps, size=max(1, int(round(len(comps) * hold_frac))), replace=False)
    size = tr.groupby("component_id").size(); target = hold_frac * len(tr); hold, tot = set(), 0
    for c in rng.permutation(comps):
        if tot >= target: break
        if tot + size[c] <= 1.3 * target: hold.add(c); tot += int(size[c])
    return tr[~tr.component_id.isin(hold)], tr[tr.component_id.isin(hold)], rng
