#!/usr/bin/env python3
"""Make a real directory for Ming-Lite-Omni: the HF cache uses symlinks into blobs/, and the model's code resolves
sibling files through os.path.realpath(__file__), which then points into blobs/. Small files are copied; the large
weight files (*.safetensors, *.pt, *.onnx) stay symlinks to the cache blobs."""
import glob, os, shutil
from pathlib import Path
from si_root import ROOT

R = ROOT
snap = Path(sorted(glob.glob(str(R / "models/hf/hub/models--inclusionAI--Ming-Lite-Omni/snapshots/*")))[-1])
dst = R / "models/ming_lite_omni"; dst.mkdir(exist_ok=True)
n_copy = n_link = 0
for src in snap.rglob("*"):
    rel = src.relative_to(snap); out = dst / rel
    if src.is_dir():
        out.mkdir(exist_ok=True); continue
    if out.exists() or out.is_symlink():
        continue
    if src.suffix in (".safetensors", ".pt", ".onnx"):
        os.symlink(os.path.realpath(src), out); n_link += 1
    else:
        shutil.copyfile(os.path.realpath(src), out); n_copy += 1
print(f"materialized {dst}: copied {n_copy}, linked {n_link}")
print("sentence_manager yaml present:", (dst / "sentence_manager/default_config.yaml").exists(), "| talker yaml:", (dst / "talker/sentence_manager/default_config.yaml").exists() if (dst / "talker").exists() else None)
