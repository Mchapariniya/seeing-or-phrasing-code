#!/usr/bin/env python3
"""Figures of the submission that are drawn from the result files (vector PDF, Source Sans lettering as in the headings; series differ in colour AND in marker shape).
  Fig3_results_overview.pdf   cue F1, option choice and likelihood choice for the constant note, the untuned and the tuned models
  Fig4_interventions.pdf      paired differences under the five test-time replacements of the body frames
Values come from pipeline/results/vl2/{score_ladder,score_extra,extras,cue_extras}_rot0.json. One summary is computed here from existing
per-moment outputs and is not in those files: the 95% cluster-bootstrap interval of the SEED MEAN of cue F1 for a model with three seeds
(the paper's own bootstrap over components, score_vl2.boot / prf). Everything drawn is also written to figures/Fig3_data.json and
figures/Fig4_data.json.     PYTHONPATH=<root>/pipeline/si_moments python scripts/make_figures.py"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

REPO = Path(__file__).resolve().parent.parent; ROOT = REPO.parent.parent; R = ROOT / "pipeline"; RES = R / "results/vl2"; OUT = REPO / "tex/figures"
for f in (REPO / "scripts/fonts").glob("*.otf"): fm.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Source Sans Pro", "font.size": 8.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 0,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
J = lambda n: json.load(open(RES / n)); MM = 1 / 25.4
# colours of the theme (tex/ijcvtheme.tex): a series keeps its colour in every figure, and its marker shape as a second encoding
K, G, LG = "#0b0b0b", "#52514e", "#c3c2b7"
BLUE, ORANGE, BLUEL, ORANGEL, BAND = "#2a78d6", "#eb6834", "#d9e8fa", "#fde3d6", "#f4f3ef"

def seedmean_cue(tags: list[str], n_boot: int = 2000) -> list[float]:
    from score_vl2 import per_event, prf
    data = pd.read_parquet(R / "manifests/facedyn_data.parquet"); d = data[data.has_frames & (data.fold == 0)].sort_values("event_id"); test = d.event_id.tolist(); comp = d.component_id.to_numpy()
    refc = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id"); PE = [per_event(t, data.set_index("event_id") if "event_id" in data.columns else data, refc).reindex(test) for t in tags]
    cols = [{k: p["llm_" + k].to_numpy(float) for k in ("tp", "fp", "fn")} for p in PE]
    stat = lambda ii: float(np.mean([prf({k: c[k][ii] for k in c})[2] for c in cols]))
    rng = np.random.default_rng(0); comps = np.unique(comp); idx = {c: np.where(comp == c)[0] for c in comps}
    v = [stat(np.concatenate([idx[c] for c in rng.choice(comps, len(comps))])) for _ in range(n_boot)]
    return [stat(np.arange(len(test))), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def fig1_assets() -> None:
    """Pictures and example texts of the overview figure, taken from the first moment of the qualitative figure (tables/fd_qual_main.tex, figures/qual_1.jpg):
    nothing is typed. Body frames and head crops are cut from the frame strip; the texts are the observer's notes and the answer of the body-frame model."""
    import re
    from PIL import Image
    im = Image.open(OUT / "qual_1.jpg"); w = im.width // 16; hb = 360; y2 = im.height - (im.height - hb - 5)
    def strip(idx, top, bot, name, gap=6):
        tiles = [im.crop((i * w, top, (i + 1) * w, bot)) for i in idx]; out = Image.new("RGB", (sum(t.width for t in tiles) + gap * (len(tiles) - 1), tiles[0].height), "white"); x = 0
        for t in tiles: out.paste(t, (x, 0)); x += t.width + gap
        out.save(OUT / name, quality=88)
    strip([0, 3, 6, 9, 12, 15], 0, hb, "Fig1_body.jpg"); strip([1, 8, 15], 0, hb, "Fig1_body_s.jpg"); strip([2, 15], y2, im.height, "Fig1_face_s.jpg"); strip([0, 9], y2, im.height, "Fig1_head_s.jpg")
    src = (REPO / "tex/tables/fd_qual_main.tex").read_text()
    def row(label):
        l = next(x for x in src.split("\n") if x.startswith(label + " &") or x.startswith("\\qobs{" + label + "} &") or x.startswith("\\qsys{" + label + "} &")); t = l.split(" & ", 1)[1]; t = re.sub(r"\\\\\[[^\]]*\]\s*$", "", t.strip())
        for _ in range(3): t = re.sub(r"\\(?:textbf|uline|qhit|qmiss|textcolor\{[a-z]+\})\{([^{}]*)\}", r"\1", t)
        b, s_ = re.match(r"(?:\\textit\{B:\}|\\qpart\{B\}) (.*?) (?:\\textit\{S:\}|\\qpart\{S\}) (.*)$", t).groups(); return b.strip(), s_.strip()
    (rb, rs), (mb, ms) = row("Observer (reference)"), row("VideoLLaMA2, tuned, body frames")
    tc = json.load(open(RES / "token_counts.json")); th = lambda n: f"{n:,}".replace(",", "{,}")       # measured by pipeline/si_moments/token_counts.py
    toks = (("ovTokVid", th(tc["vl2"]["visual_tokens_per_stream"])), ("ovTokText", th(tc["vl2"]["text_tokens_median"])), ("ovTokLabel", th(tc["vl2"]["label_line_tokens_median"])), ("ovTokGemma", th(tc["gemma"]["video_tokens_median"])))
    (OUT / "overview_example.tex").write_text("% GENERATED by scripts/make_figures.py (fig1_assets) from tables/fd_qual_main.tex and results/vl2/token_counts.json -- do not edit\n" + "".join(f"\\def\\{k}{{{v}}}\n" for k, v in (("ovRefB", rb), ("ovRefS", rs), ("ovModB", mb), ("ovModS", ms)) + toks))

def fig3() -> None:
    sc = {**J("score_extra_rot0.json"), **J("score_ladder_rot0.json")}; SA = J("extras_rot0.json")["_seedavg"]
    FAM = {"blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"], "face": ["r3g_rot0_eval", "r3g_s43_rot0_eval", "r3g_s44_rot0_eval"],
           "gblank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "gbody": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"]}
    cache = OUT / "Fig3_data.json"   # the bootstrap of the seed means takes a minute: reused with FIG_REUSE=1 when only the drawing changes
    import os
    cue = json.load(open(cache))["computed_here_seed_mean_cue_F1"] if os.environ.get("FIG_REUSE") and cache.exists() else {f: seedmean_cue(t) for f, t in FAM.items()}
    one = lambda t, m: sc[t][m][:3] if m in sc[t] else None; fam = lambda f, m: cue[f] if m == "cue_F1_llm" else SA[f][m]["all"][:3]
    rows = ["One constant note\n(no model)", "Not tuned,\nbody frames", "Tuned on blank frames\n(control)", "Tuned on body frames", "  + tracked face stream", "  + OmniHead labels\n     as text"]
    SMD = J("review_rot0.json")["state_match"]      # generated-state match (review_extras.py): single runs {acc: [est, lo, hi, n]}, seed means {mean, min, max}: the range of the three runs, as in Table fd_main
    acc = lambda t: SMD[t]["acc"][:3]; rng3 = lambda k: [SMD["seedavg_" + k][q] for q in ("mean", "min", "max")]
    V = {"cue_F1_llm": {}, "match": {}, "letter": {}, "lik": {}}
    for m in V:
        if m == "match":
            V[m]["const"] = [acc("base_const_eval")]
            V[m]["vl2"] = [None, acc("r0_rot0_eval"), rng3("blank"), rng3("body"), rng3("face"), acc("r1oh_rot0_eval")]
            V[m]["gemma"] = [None, acc("g31base_rot0_eval"), rng3("gblank"), rng3("gbody"), None, None]
            continue
        V[m]["const"] = [one("base_const_eval", m) if m == "cue_F1_llm" else None]
        V[m]["vl2"] = [None, one("r0_rot0_eval", m), fam("blank", m), fam("body", m), fam("face", m), one("r1oh_rot0_eval", m)]
        V[m]["gemma"] = [None, one("g31base_rot0_eval", m), fam("gblank", m) if m != "letter" else None, fam("gbody", m) if m != "letter" else None, None, None]
    # ---- the numbers of the paper (generated tex/numbers*.tex) that the drawn values must reproduce; the status of each difference comes from the interval keys
    import re
    NUM = {}
    for f_ in sorted((REPO / "tex").glob("numbers*.tex")): NUM.update({k: v for k, v in re.findall(r"\\@namedef\{num@([^}]+)\}\{([^}]*)\}", f_.read_text())})
    key = lambda k: float(NUM[k])
    def same(v, k): assert round(float(v), 3) == key(k), (k, v, NUM[k])
    same(V["match"]["const"][0][0], "rv.sm.bconst"); same(V["match"]["const"][0][1], "rv.sm.bconst.lo"); same(V["match"]["const"][0][2], "rv.sm.bconst.hi")
    for tag_, v, k in (("r0", V["match"]["vl2"][1], "rv.sm.r0"), ("r1oh", V["match"]["vl2"][5], "rv.sm.r1oh"), ("gbase", V["match"]["gemma"][1], "rv.sm.gbase")):
        same(v[0], k); same(v[1], k + ".lo"); same(v[2], k + ".hi")
    for v, k in ((V["match"]["vl2"][2], "blank"), (V["match"]["vl2"][3], "body"), (V["match"]["vl2"][4], "face"), (V["match"]["gemma"][2], "gblank"), (V["match"]["gemma"][3], "gbody")):
        same(v[0], f"rv.sm.seed.{k}.mean"); same(v[1], f"rv.sm.seed.{k}.min"); same(v[2], f"rv.sm.seed.{k}.max")
    # difference "body frames minus blank frames" of the plotted means, and the keys that give the paper's interval for it
    DK = {("vl2", "cue_F1_llm"): "xs.body-blank.cue_F1_llm", ("vl2", "match"): "rv.sm.seed.body-blank", ("vl2", "letter"): "xs.body-blank.letter.all", ("vl2", "lik"): "xs.body-blank.lik.all",
          ("gemma", "cue_F1_llm"): "xs.gbody-gblank.cue_F1_llm", ("gemma", "match"): "rv.sm.seed.gbody-gblank", ("gemma", "lik"): "xs.gbody-gblank.lik.all"}
    DIFF = {}
    for m in V:
        for mod in ("vl2", "gemma"):
            bl, bd = V[m][mod][2], V[m][mod][3]
            if not (bl and bd): continue
            d = bd[0] - bl[0]; k = DK.get((mod, m)); lo = hi = None; est = None
            if k:
                assert round(d, 3) == key(k + ".d"), (m, mod, d, NUM[k + ".d"]); lo, hi = key(k + ".lo"), key(k + ".hi"); est = lo > 0 or hi < 0
            DIFF[(mod, m)] = {"diff": d, "key": k, "lo": lo, "hi": hi, "excludes_zero": est}
    fig, axs = plt.subplots(1, 4, figsize=(174 * MM, 72 * MM), sharey=True); fig.subplots_adjust(left=0.165, right=0.995, top=0.855, bottom=0.175, wspace=0.09)
    lim = {"cue_F1_llm": (0.06, 0.36), "match": (0.47, 0.775), "letter": (0.47, 0.83), "lik": (0.47, 0.735)}
    tk = {"cue_F1_llm": [0.1, 0.2, 0.3], "match": [0.5, 0.6, 0.7], "letter": [0.5, 0.6, 0.7, 0.8], "lik": [0.5, 0.6, 0.7]}
    ttl = {"cue_F1_llm": "(a) Behaviour:\ncue F1", "match": "(b) State: generated-\nstate match", "letter": "(c) State:\noption choice", "lik": "(d) State:\nlikelihood choice"}
    GREY = "#8c8b84"
    for ax, m in zip(axs, V):
        ax.set_xlim(*lim[m]); ax.set_ylim(5.6, -0.6); ax.set_title(ttl[m], fontsize=9, loc="left", pad=3, fontweight="semibold", linespacing=1.05); ax.set_xticks(tk[m])
        if m != "cue_F1_llm": ax.axvline(0.5, color=G, lw=0.6, ls=":")
        c = V[m]["vl2"][2]; ax.axvspan(lim[m][0], c[0], color=BAND, zorder=0, lw=0); ax.axvline(c[0], color=BLUE, lw=0.9, ls="-", zorder=1, alpha=0.75)      # left of the control: reached without frames
        c = V[m]["gemma"][2]
        if c: ax.axvline(c[0], color=ORANGE, lw=0.9, ls="--", zorder=1, alpha=0.85)
        def pt(y, v, **kw):
            ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=0, elinewidth=1.1, ms=5.6, mew=0.9, zorder=3, **kw)
        if V[m]["const"][0]: pt(0, V[m]["const"][0], fmt="D", color=G, mfc=G, mec="white")
        for y, v in enumerate(V[m]["vl2"]):
            if v: pt(y - 0.16, v, fmt="o", color=BLUE, mfc=BLUE, mec="white")
        for y, v in enumerate(V[m]["gemma"]):
            if v: pt(y + 0.16, v, fmt="s", color=ORANGE, mfc=ORANGE, mec="white")
        for (mod, mm), D_ in DIFF.items():      # body frames minus blank frames, printed to the right of the body-frame point; black: the paper's interval excludes zero, grey: it includes zero or the status is not in the keys
            if mm != m: continue
            y = 3 + (-0.16 if mod == "vl2" else 0.16); hi = V[m][mod][3][2]
            ax.text(hi + 0.012 * (lim[m][1] - lim[m][0]), y, f"{D_['diff']:+.3f}".replace("-", "\u2212"), fontsize=6.8, va="center", ha="left", color=K if D_["excludes_zero"] else GREY, zorder=4)
        ax.tick_params(axis="x", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    axs[0].text(lim["cue_F1_llm"][0] + 0.004, -0.36, "reached without frames", fontsize=7, color=G, style="italic", va="center")
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels(rows, fontsize=8.5)
    h = [plt.Line2D([], [], marker="o", color=BLUE, mfc=BLUE, mec="white", ms=6, lw=0, label="VideoLLaMA2-7B"), plt.Line2D([], [], marker="s", color=ORANGE, mfc=ORANGE, mec="white", ms=6, lw=0, label="Gemma 4 31B"),
         plt.Line2D([], [], marker="D", color=G, mfc=G, mec="white", ms=5.6, lw=0, label="constant note"), plt.Line2D([], [], color=BLUE, lw=1.0, ls="-", alpha=0.75, label="control (VideoLLaMA2)"), plt.Line2D([], [], color=ORANGE, lw=1.0, ls="--", alpha=0.85, label="control (Gemma)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.3, handlelength=1.6, bbox_to_anchor=(0.5, -0.012))
    fig.canvas.draw(); fig.savefig(OUT / "Fig3_results_overview.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig3_results_overview.png", bbox_inches="tight", pad_inches=0.02)
    ticks = sorted({t.get_text().replace("\u2212", "-") for ax in axs for t in ax.get_xticklabels()})
    for (mod, mm), D_ in DIFF.items(): print("Fig3 difference", mod, mm, f"{D_['diff']:+.3f}", "black" if D_["excludes_zero"] else "grey", D_["key"], D_["lo"], D_["hi"])
    (OUT / "Fig3_data.json").write_text(json.dumps({"rows": [r.replace("\n", " ") for r in rows], "values_est_lo_hi": V, "computed_here_seed_mean_cue_F1": cue, "difference_body_minus_blank": {f"{mo}|{mm}": d_ for (mo, mm), d_ in DIFF.items()}, "_axis_ticks": ticks}, indent=1))

def fig4() -> None:
    """two rows of four panels: the value of each measure under each replacement (top), and the paired difference to the model with its own frames (bottom)"""
    sc = J("score_extra_rot0.json"); CX = J("cue_extras_rot0.json")["region"]
    rep = [("bodyblank", "Blank frames"), ("bodyswap", "Another person"), ("bodyperson", "Same person,\nanother moment"), ("bodystatic", "One frame,\nrepeated"), ("bodyshuffle", "Frames in\nrandom order")]
    own, ctl_t = "r1g_rot0_eval", "r1blank_rot0_eval"; tag = lambda k: f"r1g_{k}_rot0_eval"; dkey = lambda k: f"{tag(k)}__minus__{own}"; ctl = f"{own}__minus__{ctl_t}"
    P = [("Cue F1, all cues", lambda k: sc[k]["cue_F1_llm"][:3], (0.10, 0.27)), ("F1 of face cues", lambda k: CX[k]["face"]["F1"][:3], (0.08, 0.27)), ("F1 of hand cues", lambda k: CX[k]["hands"]["F1"][:3], (0.04, 0.42)), ("Option choice", lambda k: sc[k]["letter"][:3], (0.62, 0.76))]
    fig, axs = plt.subplots(2, 4, figsize=(174 * MM, 112 * MM), sharey=True); fig.subplots_adjust(left=0.135, right=0.99, top=0.945, bottom=0.118, wspace=0.12, hspace=0.30); D = {}
    labs = ["Own frames"] + [l for _, l in rep]
    def pt(ax, y, v, **kw): ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=0, elinewidth=1.1, ms=5.6, mew=0.9, zorder=3, **kw)
    for j, (ttl, get, lim) in enumerate(P):
        top, bot = axs[0, j], axs[1, j]; D[ttl] = {"value": {}, "difference_to_own_frames": {}}
        c = get(ctl_t); v = get(own); D[ttl]["value"]["control"] = c; D[ttl]["value"]["Own frames"] = v
        top.axvspan(c[0], v[0], color=BLUEL, zorder=0, lw=0); top.axvline(c[0], color=G, lw=1.0, ls="--", zorder=1)       # the band between control and own frames: what the frames add
        pt(top, 0, v, fmt="o", color=K, mfc="white", mec=K)
        dc = -get(ctl)[0]; bot.axvspan(dc, 0, color=BLUEL, zorder=0, lw=0); bot.axvline(0, color=K, lw=0.6, zorder=1); bot.axvline(dc, color=G, lw=1.0, ls="--", zorder=1); D[ttl]["difference_to_own_frames"]["control"] = dc
        for y, (k, lab) in enumerate(rep, start=1):
            v = get(tag(k)); pt(top, y, v, fmt="o", color=BLUE, mfc=BLUE, mec="white"); D[ttl]["value"][lab.replace("\n", " ")] = v
            d = get(dkey(k)); pt(bot, y, d, fmt="o", color=BLUE, mfc=BLUE, mec="white"); D[ttl]["difference_to_own_frames"][lab.replace("\n", " ")] = d
        top.set_title(ttl, fontsize=9, loc="left", pad=4, fontweight="semibold"); top.set_xlim(*lim); bot.set_xlim(-0.31, 0.045); bot.set_xticks([-0.3, -0.2, -0.1, 0.0])
        for ax in (top, bot): ax.set_ylim(5.6, -0.6); ax.tick_params(axis="x", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    for i in (0, 1): axs[i, 0].set_yticks(range(len(labs))); axs[i, 0].set_yticklabels(labs, fontsize=8.5)
    fig.text(0.56, 0.513, "(a) Value of the measure", ha="center", fontsize=9, fontweight="semibold"); fig.text(0.56, 0.047, "(b) Paired difference to the model with its own frames", ha="center", fontsize=9, fontweight="semibold")
    from matplotlib.patches import Patch
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=K, mfc="white", mec=K, ms=6, lw=0, label="own frames"), plt.Line2D([], [], marker="o", color=BLUE, mfc=BLUE, mec="white", ms=6, lw=0, label="frames replaced"),
                        plt.Line2D([], [], color=G, lw=1.0, ls="--", label="model tuned on blank frames (control)"), Patch(facecolor=BLUEL, edgecolor="none", label="from control to own frames")],
               loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.014), columnspacing=1.4, handlelength=1.6, handletextpad=0.5)
    fig.canvas.draw(); D["_axis_ticks"] = sorted({t.get_text().replace("\u2212", "-") for ax in axs.ravel() for t in ax.get_xticklabels()})
    fig.savefig(OUT / "Fig4_interventions.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig4_interventions.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); (OUT / "Fig4_data.json").write_text(json.dumps(D, indent=1))


# ---------------------------------------------------------------- version 3.3: the ablations as figures (values with 95% intervals; first seed)
def _pt(ax, x, y, v, **kw): ax.errorbar(x, y, xerr=None, yerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=0, elinewidth=1.1, ms=5.6, mew=0.9, zorder=3, **kw)

def fig_transcript() -> None:
    """Experiment 2: models tuned and tested with or without the transcript, on blank or on body frames"""
    sc = {**J("score_extra_rot0.json"), **J("score_ladder_rot0.json")}; T_ = {("yes", "blank"): "r1blank_rot0_eval", ("yes", "body"): "r1g_rot0_eval", ("no", "blank"): "r1blank_noT_rot0_eval", ("no", "body"): "r1g_noT_rot0_eval"}
    fig, axs = plt.subplots(1, 2, figsize=(84 * MM, 52 * MM)); fig.subplots_adjust(left=0.13, right=0.99, top=0.88, bottom=0.27, wspace=0.42); D = {}
    for ax, (m, ttl, lim) in zip(axs, (("cue_F1_llm", "(a) Behaviour: cue F1", (0.0, 0.30)), ("letter", "(b) State: option choice", (0.5, 0.78)))):
        for j, tr in enumerate(("yes", "no")):
            for k, (fr, col) in enumerate((("blank", G), ("body", BLUE))):
                v = sc[T_[(tr, fr)]][m][:3]; x = j + (k - 0.5) * 0.36; ax.bar(x, v[0] - lim[0], 0.32, bottom=lim[0], color=col, zorder=2); ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=K, elinewidth=0.9, capsize=1.5, zorder=3)
                ax.text(x, v[2] + (lim[1] - lim[0]) * 0.025, f"{v[0]:.3f}", ha="center", va="bottom", fontsize=7); D[f"{m}|transcript {tr}|{fr} frames"] = v
        ax.set_ylim(*lim); ax.set_xticks([0, 1]); ax.set_xticklabels(["with\ntranscript", "without\ntranscript"], fontsize=8); ax.set_title(ttl, fontsize=8.5, loc="left", pad=4, fontweight="semibold"); ax.tick_params(axis="y", labelsize=7.5); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=G, label="blank frames"), Patch(facecolor=BLUE, label="body frames")], loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.02), columnspacing=1.6, handlelength=1.2)
    fig.canvas.draw(); D["_axis_ticks"] = sorted({t.get_text().replace("\u2212", "-") for ax in axs for t in ax.get_yticklabels()})
    fig.savefig(OUT / "Fig_transcript.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig_transcript.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); (OUT / "Fig_transcript_data.json").write_text(json.dumps(D, indent=1))

def fig_replace() -> None:
    """Experiment 3: the body frames replaced at test time, for both base models (rows) and three scores (columns)"""
    sc = J("score_extra_rot0.json"); CX = J("cue_extras_rot0.json")["region"]; S_ = J("score_ginterv_rot0.json"); G_ = J("ginterv_regions_rot0.json"); I3 = J("interv_seeds_rot0.json")      # VideoLLaMA2: mean over the three seeds (interv_seeds_score.py); Gemma: first seed
    kinds = [("own", "Own frames"), ("blank", "Blank frames"), ("swap", "Another person"), ("person", "Same person,\nanother moment"), ("static", "One repeated frame"), ("shuffle", "Random order")]
    vt = lambda k: "r1g_rot0_eval" if k == "own" else f"r1g_body{k}_rot0_eval"; gt = lambda k: "g31body_rot0_eval" if k == "own" else f"g31body_body{k}_rot0_eval"
    get = {("v", "all"): lambda k: I3[k]["all"]["mean"][:3], ("v", "hands"): lambda k: I3[k]["hands"]["mean"][:3], ("v", "face"): lambda k: I3[k]["face"]["mean"][:3],
           ("g", "all"): lambda k: S_[gt(k)]["cue_F1_llm"][:3], ("g", "hands"): lambda k: G_[gt(k)]["hands"]["F1"][:3], ("g", "face"): lambda k: G_[gt(k)]["face"]["F1"][:3]}
    ctl = {("v", "all"): I3["ctl"]["all"]["mean"][0], ("v", "hands"): I3["ctl"]["hands"]["mean"][0], ("v", "face"): I3["ctl"]["face"]["mean"][0],
           ("g", "all"): S_["g31blank_rot0_eval"]["cue_F1_llm"][0], ("g", "hands"): G_["g31blank_rot0_eval"]["hands"]["F1"][0], ("g", "face"): G_["g31blank_rot0_eval"]["face"]["F1"][0]}
    fig, axs = plt.subplots(2, 3, figsize=(174 * MM, 116 * MM), sharey=True); fig.subplots_adjust(left=0.150, right=0.99, top=0.90, bottom=0.11, wspace=0.10, hspace=0.50); D = {}
    for i, (mk, mname, col, tint) in enumerate((("v", "VideoLLaMA2", BLUE, BLUEL), ("g", "Gemma 4 31B", ORANGE, ORANGEL))):      # panel labels as in the authors' export of 8 December 2026; the caption says which rows are means
        for j, (rk, ttl) in enumerate((("all", "Cue F1, all cues"), ("hands", "F1 of hand cues"), ("face", "F1 of face cues"))):
            ax = axs[i, j]; own = get[(mk, rk)]("own"); c = ctl[(mk, rk)]; ax.axvspan(min(c, own[0]), max(c, own[0]), color=tint, zorder=0, lw=0); ax.axvline(c, color=G, lw=1.0, ls="--", zorder=1)
            for y, (k, lab) in enumerate(kinds):
                v = get[(mk, rk)](k); ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=0, elinewidth=1.1, ms=5.6, mew=0.9, zorder=3, fmt="o" if mk == "v" else "s", color=K if k == "own" else col, mfc="white" if k == "own" else col, mec=K if k == "own" else "white")
                D[f"{mname}|{ttl}|{lab.replace(chr(10), ' ')}"] = v
            D[f"{mname}|{ttl}|control"] = c
            ax.set_ylim(5.6, -0.6); ax.tick_params(axis="x", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True); ax.set_title(ttl, fontsize=9, loc="left", pad=4, fontweight="semibold")
        axs[i, 0].annotate(mname, xy=(0, 1.0), xycoords="axes fraction", xytext=(0, 19), textcoords="offset points", fontsize=9.5, fontweight="bold", color=col, ha="left", va="bottom")
        axs[i, 0].set_yticks(range(len(kinds))); axs[i, 0].set_yticklabels([l for _, l in kinds], fontsize=8.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=K, mfc="white", mec=K, ms=6, lw=0, label="own frames"), plt.Line2D([], [], marker="o", color=BLUE, mfc=BLUE, mec="white", ms=6, lw=0, label="frames replaced, VideoLLaMA2"),
                        plt.Line2D([], [], marker="s", color=ORANGE, mfc=ORANGE, mec="white", ms=6, lw=0, label="frames replaced, Gemma"), plt.Line2D([], [], color=G, lw=1.0, ls="--", label="model tuned on blank frames (control)")],
               loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.012), columnspacing=1.4, handlelength=1.6, handletextpad=0.5)
    fig.canvas.draw(); D["_axis_ticks"] = sorted({t.get_text().replace("\u2212", "-") for ax in axs.ravel() for t in ax.get_xticklabels()})
    fig.savefig(OUT / "Fig_replacements.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig_replacements.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); (OUT / "Fig_replacements_data.json").write_text(json.dumps(D, indent=1))

def fig_face() -> None:
    """Experiment 4: the second input of the describer, one row per variant (first seed), four scores"""
    sc = {**J("score_extra_rot0.json"), **J("score_ladder_rot0.json")}; CX = J("cue_extras_rot0.json")["region"]
    rows = [("r1g_rot0_eval", "Body frames only"), ("r5g_rot0_eval", "+ body frames again\n(token-matched control)"), ("r2g_rot0_eval", "+ face stream, fixed box"), ("r3g_rot0_eval", "+ face stream, tracked"),
            ("r4g_rot0_eval", "+ FaceXFormer tokens"), ("r6g_rot0_eval", "+ OmniHead tokens"), ("r1oh_rot0_eval", "+ OmniHead labels\nas text")]
    P = [("F1 of face cues", lambda t: CX[t]["face"]["F1"][:3]), ("F1 of hand cues", lambda t: CX[t]["hands"]["F1"][:3]), ("Cue F1, all cues", lambda t: sc[t]["cue_F1_llm"][:3]), ("State: option choice", lambda t: sc[t]["letter"][:3])]
    fig, axs = plt.subplots(1, 4, figsize=(174 * MM, 62 * MM), sharey=True); fig.subplots_adjust(left=0.185, right=0.99, top=0.90, bottom=0.11, wspace=0.10); D = {}
    for ax, (ttl, get) in zip(axs, P):
        b = get(rows[0][0]); ax.axvline(b[0], color=G, lw=1.0, ls="--", zorder=1)
        for y, (t, lab) in enumerate(rows):
            v = get(t); col = K if y == 0 else (G if y == 1 else BLUE); ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=0, elinewidth=1.1, ms=5.6, mew=0.9, zorder=3, fmt="o", color=col, mfc="white" if y == 0 else col, mec=K if y == 0 else "white"); D[f"{ttl}|{lab.replace(chr(10), ' ')}"] = v
        ax.set_ylim(len(rows) - 0.4, -0.6); ax.set_title(ttl, fontsize=9, loc="left", pad=4, fontweight="semibold"); ax.tick_params(axis="x", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([l for _, l in rows], fontsize=8.5)
    fig.canvas.draw(); D["_axis_ticks"] = sorted({t.get_text().replace("\u2212", "-") for ax in axs for t in ax.get_xticklabels()})
    fig.savefig(OUT / "Fig_face_inputs.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig_face_inputs.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); (OUT / "Fig_face_inputs_data.json").write_text(json.dumps(D, indent=1))

if __name__ == "__main__":
    fig1_assets(); fig3(); fig4(); fig_transcript(); fig_replace(); fig_face(); print("wrote the assets of Fig. 1, Fig3 and Fig4 to", OUT)
