#!/usr/bin/env python3
"""Summarise the LoRA hyperparameter search (models/facedyn/hp_*/train_log.json): inner hold-out loss curve and task check."""
import glob, json
from pathlib import Path
from si_root import ROOT

R = ROOT
rows = []
for f in sorted(glob.glob(str(R / "models/facedyn/hp_*/train_log.json"))):
    j = json.load(open(f)); a = j["args"]; log = j["log"]; v = [(x.get("epoch_frac", x.get("epoch", 0)), x["val_loss"]) for x in log if "val_loss" in x and x.get("step", 1) != 0]
    ep = [x for x in log if "epoch" in x]; best = min(v, key=lambda t: t[1]) if v else (0, float("nan"))
    rows.append((best[1], f"{a['tag'][3:]:26s} n_train {j['n_train']} hold {j['n_val']} | best hold-out loss {best[1]:.3f} at epoch {best[0]:.2f} | per epoch: " +
                 "  ".join(f"e{x['epoch']} train {x['train_loss']:.2f} hold {x['val_loss']:.3f} 2AFC {x['val_letter']:.3f}" for x in ep) + f" | start 2AFC {log[0].get('val_letter', float('nan')):.3f}"))
for _, r in sorted(rows): print(r)
if not rows: print("no finished epochs yet")
