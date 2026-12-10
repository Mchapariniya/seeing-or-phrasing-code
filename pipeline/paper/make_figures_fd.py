#!/usr/bin/env python3
"""Figures of the method section, from result files only.
  fd_search.pdf   held-out loss of the adapter search (models/facedyn/hp_*/train_log.json) against training epochs.
Three groups, so that identity never rests on colour alone (colour + line style + direct label):
  the large adapter (runs A, B), the selected run (G), the other settings (grey).
  python make_figures_fd.py"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

ROOT = Path(os.environ.get("SI_ROOT") or Path(__file__).resolve().parents[2])


R = ROOT; OUT = R / "pipeline/paper/ijcv/figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, VERMILLION, GREY = "#0072B2", "#D55E00", "#9a9992"   # Okabe-Ito blue / vermillion: separable under colour-vision deficiency
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})

def search() -> None:
    runs = {p.parent.name.split("_")[1]: json.load(open(p)) for p in sorted((R / "models/facedyn").glob("hp_*/train_log.json"))}
    fig, ax = plt.subplots(figsize=(3.35, 2.45)); ends = {}
    for x, lg in sorted(runs.items(), key=lambda kv: kv[0] in "ABG"):   # grey first, highlighted runs on top
        per_epoch = next(e["step"] for e in lg["log"] if e.get("epoch") == 1)
        pts = sorted((e["step"] / per_epoch, e["val_loss"]) for e in lg["log"] if e["step"] > 0)
        xs, ys = zip(*pts)
        col, lw, ls, z = (VERMILLION, 1.3, "--", 3) if x in "AB" else (BLUE, 1.6, "-", 4) if x == "G" else (GREY, 0.8, "-", 2)
        ax.plot(xs, ys, color=col, lw=lw, ls=ls, zorder=z, solid_capstyle="round"); ends[x] = (xs[-1], ys[-1])
    for e in (1, 2): ax.axvline(e, color=GRID, lw=0.6, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlim(0.2, 3.62); ax.set_xticks([1, 2, 3]); ax.set_xlabel("Training epochs"); ax.set_ylabel("Loss on held-out people")
    ya = (ends["A"][1] + ends["B"][1]) / 2
    ax.text(3.05, ya, "large\nadapter\n(A, B)", va="center", ha="left", color=INK, fontsize=6.5)
    ax.text(3.05, ends["G"][1] + 0.012, "selected (G)", va="center", ha="left", color=INK, fontsize=6.5)
    others = [v[1] for k, v in ends.items() if k not in "ABG"]
    ax.text(3.05, (sorted(others)[0] + sorted(others)[1]) / 2, "other\nsettings", va="center", ha="left", color=MUTED, fontsize=6.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=VERMILLION, lw=1.3, ls="--", label="large adapter"), Line2D([], [], color=BLUE, lw=1.6, label="selected"),
                       Line2D([], [], color=GREY, lw=0.8, label="other settings")], loc="upper left", frameon=False, fontsize=6.5, handlelength=2.2, labelcolor=INK)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "fd_search.pdf"); fig.savefig(OUT / "fd_search.png", dpi=220); plt.close(fig)
    print("wrote", OUT / "fd_search.pdf", f"({len(runs)} runs)")

def qual(n_show: int = 16) -> None:
    """Frame strips for the qualitative comparison, one per moment listed by make_tables.py (tables/fd_qual_ids.json).
    Top row: the 16 body frames as the model receives them (data/facedyn/frames/<event>.npz).
    Bottom row: a wider view of the head at the same time points, cut from the native video for display only (make_qual_faces.py,
    data/facedyn/frames_qual/<event>.npz), with the box of the tracked face frame that the model receives drawn as an outline. If the display
    crops do not exist, the tracked face frames themselves are shown. The moments are improvised recordings (trained actors)."""
    import numpy as np
    from PIL import Image, ImageDraw
    f = R / "pipeline/paper/ijcv/tables/fd_qual_ids.json"
    if not f.exists(): return
    for i, e in enumerate(json.load(open(f))):
        z = np.load(R / "data/facedyn/frames" / f"{e}.npz"); idx = np.linspace(0, len(z["body"]) - 1, n_show).round().astype(int)
        body = np.hstack([z["body"][j] for j in idx]); w = body.shape[1]; q = R / "data/facedyn/frames_qual" / f"{e}.npz"; tiles = []
        if q.exists():
            zq = np.load(q)
            for j in idx:
                im = Image.fromarray(zq["face"][j]); d = ImageDraw.Draw(im); x0, y0, x1, y1 = [float(v) for v in zq["model_box"][j]]
                d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(0, 0, 0), width=1); d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=2)   # white line with a dark edge: visible on any background
                tiles.append(np.asarray(im))
        else: tiles = [z["face"][j] for j in idx]
        face = np.hstack(tiles); face = np.asarray(Image.fromarray(face).resize((w, int(round(face.shape[0] * w / face.shape[1]))), Image.LANCZOS))
        gap = np.full((6, w, 3), 255, np.uint8); Image.fromarray(np.vstack([body, gap, face])).save(OUT / f"qual_{i + 1}.jpg", quality=88)
    print("wrote", i + 1, "frame strips to", OUT)

def qual2() -> None:
    """Frame strips for the appendix comparison of further models (tables/fd_qual2_ids.json, written by make_tables.py): the 16 body frames
    as the models receive them. Improvised recordings only (trained actors)."""
    import numpy as np
    from PIL import Image
    f = R / "pipeline/paper/ijcv/tables/fd_qual2_ids.json"
    if not f.exists(): return
    ids = json.load(open(f))
    for i, e in enumerate(ids):
        z = np.load(R / "data/facedyn/frames" / f"{e}.npz"); Image.fromarray(np.hstack(list(z["body"]))).save(OUT / f"qualb_{i + 1}.jpg", quality=88)
    print("wrote", len(ids), "frame strips (appendix) to", OUT)

if __name__ == "__main__":
    search(); qual(); qual2()
