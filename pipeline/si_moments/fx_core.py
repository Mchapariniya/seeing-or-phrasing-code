#!/usr/bin/env python3
"""FaceXFormer as the auxiliary facial visual encoder (module M5; arXiv 2501.07978 Sect. 4.2 uses FaceXFormer for this purpose).
Only the ENCODER of FaceXFormer is used: the Swin-B backbone, the four per-scale linear layers and the 1x1 fusion convolution, which give
the unified face representation (256 channels at 56x56 for a 224x224 face image) that FaceXFormer's task decoder reads. The task decoder
(landmarks, head pose, attributes, parsing) is not used. Weights: kartiknarayan/facexformer ckpts/model.pt ('state_dict_backbone').
The module structure follows network/models/facexformer.py of the authors' repository (read, not imported)."""
from __future__ import annotations
import glob
import torch, torch.nn as nn, torch.nn.functional as F
from si_root import ROOT


CKPT = str(ROOT / "models/hf/hub/models--kartiknarayan--facexformer/snapshots/*/ckpts/model.pt")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

class _MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__(); self.proj = nn.Linear(d, 256)
    def forward(self, x): return self.proj(x.flatten(2).transpose(1, 2))

class FaceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import swin_b
        self.backbone = nn.Sequential(*(list(swin_b(weights=None).children())[:-1]))
        self.linear_c = nn.ModuleList([_MLP(d) for d in (128, 256, 512, 1024)]); self.linear_fuse = nn.Conv2d(1024, 256, 1, bias=False)
        sd = torch.load(glob.glob(CKPT)[0], map_location="cpu", weights_only=True)["state_dict_backbone"]
        own = self.state_dict(); use = {k: v for k, v in sd.items() if k in own}; assert set(use) == set(own), sorted(set(own) - set(use))[:5]
        self.load_state_dict(use); self.eval()
        for p in self.parameters(): p.requires_grad = False

    @torch.no_grad()
    def forward(self, frames_uint8: torch.Tensor, grid: int = 4) -> torch.Tensor:
        """frames [N, 224, 224, 3] uint8 (RGB) -> [N, grid*grid, 256]: the fused face representation, average-pooled to grid x grid"""
        x = frames_uint8.permute(0, 3, 1, 2).float() / 255.0
        x = (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        if x.shape[-1] != 224: x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        feats = []; h = x
        for i, layer in enumerate(self.backbone[0]):          # torchvision Swin: features[1,3,5,7] are the outputs of the four stages (NHWC)
            h = layer(h)
            if i in (1, 3, 5, 7): feats.append(h.permute(0, 3, 1, 2).contiguous())
        size = feats[0].shape[2:]; hs = []
        for f, mlp in zip(feats, self.linear_c):
            b, _, hh, ww = f.shape; hs.append(F.interpolate(mlp(f).permute(0, 2, 1).reshape(b, -1, hh, ww), size=size, mode="bilinear", align_corners=False))
        fused = self.linear_fuse(torch.cat(hs[::-1], dim=1))
        return F.adaptive_avg_pool2d(fused, grid).flatten(2).transpose(1, 2)
