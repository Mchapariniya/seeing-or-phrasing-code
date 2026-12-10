"""FaceDyn M2: VideoLLaMA2-7B-16F wrapper (authors' code under code/videollama2_src, run in env_vl2).
Uses the authors' own inference path (`mm_infer`: system prompt, chat template, multimodal tokenisation) so that zero-shot
behaviour is theirs; adds (a) frames-from-array preprocessing identical to their video preprocessing ('pad' to square with
the CLIP mean colour, CLIP ViT-L/14-336 processor) and (b) access to the first generated token's scores for letter readouts."""
from __future__ import annotations
import glob, sys
from pathlib import Path
import numpy as np
from si_root import ROOT


R = ROOT; SRC = R / "code/videollama2_src/VideoLLaMA2-main"
sys.path.insert(0, str(SRC))

class VL2:
    def __init__(self, path: str | None = None):
        import torch
        from PIL import Image
        import videollama2
        from videollama2.model import load_pretrained_model
        from videollama2.mm_utils import get_model_name_from_path, expand2square
        self.torch, self.Image, self.vl2, self.expand = torch, Image, videollama2, expand2square
        path = path or sorted(glob.glob(str(R / "models/hf/hub/models--DAMO-NLP-SG--VideoLLaMA2-7B-16F/snapshots/*")))[-1]
        self.tok, self.model, self.proc, _ = load_pretrained_model(path, None, get_model_name_from_path(path))
        if self.tok.pad_token is None and self.tok.unk_token is not None: self.tok.pad_token = self.tok.unk_token
        self.model.eval(); self.last_scores = None; orig = self.model.generate
        def gen(*a, **k):
            out = orig(*a, **k, output_scores=True, return_dict_in_generate=True); self.last_scores = out.scores; return out.sequences
        self.model.generate = gen
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.A = sorted({enc("A")[-1], enc(" A")[-1], enc("\nA")[-1]}); self.B = sorted({enc("B")[-1], enc(" B")[-1], enc("\nB")[-1]})
    def frames(self, arr: np.ndarray):
        """uint8 RGB frames [T,H,W,3] -> tensor [T,3,336,336], as the authors' process_video(aspect_ratio='pad')"""
        bg = tuple(int(x * 255) for x in self.proc.image_mean)
        return self.proc.preprocess([self.expand(self.Image.fromarray(f), bg) for f in arr], return_tensors="pt")["pixel_values"]
    def generate(self, video, instruct: str, max_new_tokens: int = 120) -> str:
        return self.vl2.mm_infer(video, instruct, model=self.model, tokenizer=self.tok, modal="video" if video is not None else "text", do_sample=False, max_new_tokens=max_new_tokens)
    def letter(self, video, instruct: str) -> tuple[float, float, str]:
        """p(A) renormalised over {A, B}, the probability mass on the two letters, and the decoded first token"""
        torch = self.torch
        out = self.vl2.mm_infer(video, instruct, model=self.model, tokenizer=self.tok, modal="video" if video is not None else "text", do_sample=False, max_new_tokens=1)
        lp = self.last_scores[0][0].float().log_softmax(-1); pa, pb = torch.logsumexp(lp[self.A], 0), torch.logsumexp(lp[self.B], 0)
        return float(torch.softmax(torch.stack([pa, pb]), 0)[0]), float(torch.exp(pa) + torch.exp(pb)), out


# ------------------------------------------------------------------ shared prompt construction for training and evaluation
def system_message() -> list:
    """the system message of the authors' mm_infer, read from their source so that fine-tuned and zero-shot inputs agree"""
    import ast
    tree = ast.parse((SRC / "videollama2/__init__.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "system_message" and isinstance(node.value, ast.List) and node.value.elts:
            return ast.literal_eval(node.value)
    raise RuntimeError("system message not found in the authors' code")

INTRO = "The video shows the TARGET person in a two-person conversation; it ends at the moment of interest."
INTRO_FACE = INTRO + " A second video shows a close-up of the TARGET person's face over the same seconds."

def user_text(instruction: str, fmt: str, transcript: str | None, n_video: int = 1) -> str:
    return ("<video>\n" * n_video) + (INTRO_FACE if n_video == 2 else INTRO) + ("\n" + transcript if transcript else "") + "\n\n" + instruction + "\n" + fmt

def prompt_ids(tok, text: str, sysmsg: list) -> list[int]:
    from videollama2.mm_utils import tokenizer_multimodal_token
    prompt = tok.apply_chat_template(sysmsg + [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tokenizer_multimodal_token(prompt, tok, "<video>")


# ---------------------------------------------------------------- module M5: auxiliary face encoder (FaceXFormer features -> facial prior tokens)
class FaceFeatures:
    """precomputed features of a frozen face model, [16 time points, tokens, 256] per event.
    kind "fx": FaceXFormer encoder on the tracked face frames (make_fx_features.py), 16 tokens per time point (4 x 4 grid);
    kind "oh": OmniHead (make_oh_features.py), 8 tokens per time point: the pooled feature map and the 7 task tokens (head gesture, blink,
               saccade, expression, action units, valence/arousal, gaze), each from the one-second window around the time point;
    kind "ohs": OmniHead's feature map pooled to a 4 x 4 grid, 16 tokens per time point."""
    def __init__(self, kind: str = "fx"):
        import numpy as np, pandas as pd
        f, i = {"fx": ("fx_feat.npy", "fx_index.parquet"), "oh": ("oh_feat.npy", "oh_index.parquet"), "ohs": ("oh_smap.npy", "oh_index.parquet")}[kind]
        self.feat = np.load(R / "data/facedyn" / f, mmap_mode="r"); ix = pd.read_parquet(R / "data/facedyn" / i); self.row = dict(zip(ix.event_id, ix.row))
    def __call__(self, event_id: str):
        import numpy as np, torch
        return torch.from_numpy(np.asarray(self.feat[self.row[event_id]], dtype=np.float32))

def add_face_projector(model):
    """Adds a trainable projector (LayerNorm, Linear, GELU, Linear) from the 256-d face features to the language model's embedding space and lets
    the authors' code accept items of modality 'face': such an item replaces a <video> placeholder by its tokens (16 x 16 = 256 for FaceXFormer, 16 x 8 = 128 for OmniHead)."""
    import types, torch, torch.nn as nn
    h = model.config.hidden_size
    model.face_projector = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, h), nn.GELU(), nn.Linear(h, h)).to(model.device, torch.bfloat16)
    nn.init.zeros_(model.face_projector[3].weight); nn.init.zeros_(model.face_projector[3].bias)   # start as zero tokens: random tokens raised the starting loss from 3.0 to 4.8 (smoke 8513091)
    orig = model.encode_images_or_videos
    def encode(self, images):
        vid = [(d, k) for d, k in images if k != "face"]; vf = orig(vid) if vid else []; out, i = [], 0
        for d, k in images:
            if k == "face": out.append(self.face_projector(d.reshape(-1, d.shape[-1]).to(self.face_projector[1].weight.dtype)))
            else: out.append(vf[i]); i += 1
        return out
    model.encode_images_or_videos = types.MethodType(encode, model); return model
