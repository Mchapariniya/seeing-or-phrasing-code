#!/usr/bin/env python3
"""Evaluate a trained FaceDyn run at the epoch with the lowest inner hold-out loss (read from models/facedyn/<tag>/train_log.json;
never from the evaluation fold), so that training and evaluation can be chained as cluster jobs without a person in between.
All other arguments are passed to eval_vl2.py.   eval_selected.py --tag r1blank_rot0 --rung R1 --rotation 0 --blank-video"""
import json, sys
from pathlib import Path
from si_root import ROOT

i = sys.argv.index("--tag"); tag = sys.argv[i + 1]; rest = sys.argv[1:i] + sys.argv[i + 2:]
lg = json.load(open((ROOT / "models/facedyn") / tag / "train_log.json")); ep = {e["epoch"]: e["val_loss"] for e in lg["log"] if "epoch" in e}
best = min(ep, key=ep.get); print(f"{tag}: inner hold-out loss per epoch {ep} -> epoch {best}", flush=True)
out = f"{tag}_eval"
if "--out-tag" in rest: j = rest.index("--out-tag"); out = rest[j + 1]; rest = rest[:j] + rest[j + 2:]   # another output name for a test-time variant of the same checkpoint
sys.argv = ["eval_vl2.py", "--out-tag", out, "--adapter", f"{tag}_ep{best}"] + rest
import eval_vl2
raise SystemExit(eval_vl2.main())
