#!/usr/bin/env python3
"""Statistics of the notes and of the cue ontology in the paper's split (rotation 0: training 3,128, validation 820, test 782 moments), read from the stored files; no model is run.
Writes
  tex/numbers_data.tex            number macros ds.*  (keys that the paper already has are NOT repeated: they are asserted equal to the existing key)
  tex/figures/Fig_data.pdf/.png   one figure (a: cue shares, b: cumulative coverage, c: test notes seen in training, d: moments per split and condition); aggregates only
  tex/figures/Fig_data_data.json  the plotted values
  tex/tables/data_stats.tex       the data table of the appendix
  tex/tables/data_rare_cues.tex   exploratory: cue recall on frequent and rare cues, blank-frame control against body-frame model (VideoLLaMA2, Gemma)
Sources as in docs/supervisor_feedback_2026-12-09/C_diversity.py: pipeline/manifests/{facedyn_data,facedyn_split,cues_3pv}.parquet and results/vl2/<run>/gen_cues.parquet.
Bootstrap of the rare-cue analysis as in scripts/extra_summaries.py (paired by moment, 2,000 draws of whole components, rng seed 0, percentile interval; mean over the three runs).
    PYTHONNOUSERSITE=1 env/bin/python scripts/make_data_stats.py"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

REPO = Path(__file__).resolve().parent.parent; ROOT = REPO.parent.parent; R = ROOT / "pipeline"; RES = R / "results/vl2"; T = REPO / "tex"; OUT = T / "figures"
sys.path.insert(0, str(R / "si_moments")); from cue_ontology import CUE_KEYS, ONTOLOGY
for f in (REPO / "scripts/fonts").glob("*.otf"): fm.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Source Sans Pro", "font.size": 8.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,   # as scripts/make_figures.py
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
MM = 1 / 25.4; K, G, LG = "#0b0b0b", "#52514e", "#c3c2b7"; BLUE, ORANGE, BLUEL, ORANGEL, BAND = "#2a78d6", "#eb6834", "#d9e8fa", "#fde3d6", "#f4f3ef"

# ------------------------------------------------------------------ the paper's keys (for the assertions)
N_OLD = {}
for f in sorted(T.glob("numbers*.tex")):
    if f.name != "numbers_data.tex": N_OLD.update(dict(re.findall(r"\\@namedef\{num@([^}]+)\}\{(.*)\}$", f.read_text(), re.M)))
plain = lambda s: s.replace("{,}", "").replace("+", "")
def same_as(key: str, mine: str) -> None:
    assert key in N_OLD, f"existing key {key} not found"; assert plain(N_OLD[key]) == plain(mine), f"{key}: paper {N_OLD[key]} != recomputed {mine}"; CHECKED[key] = N_OLD[key]
CHECKED: dict[str, str] = {}
cnt = lambda n: f"{int(n):,}".replace(",", "{,}"); pct = lambda x: f"{100 * x:.1f}"; f2 = lambda x: f"{x:.2f}"; f1 = lambda x: f"{x:.1f}"; f3 = lambda x: f"{x:.3f}"; sg3 = lambda x: f"{x:+.3f}"
X: dict[str, str] = {}

# ------------------------------------------------------------------ data
data = pd.read_parquet(R / "manifests/facedyn_data.parquet"); sp = pd.read_parquet(R / "manifests/facedyn_split.parquet")
d = data.merge(sp[["event_id", "split"]], on="event_id"); ref = pd.read_parquet(R / "manifests/cues_3pv.parquet").set_index("event_id"); L = ["llm_" + k for k in CUE_KEYS]
SPL = ("train", "val", "test"); NAME = {"train": "training", "val": "validation", "test": "test"}
tk = d.event_id.str.split("_"); d["person"] = tk.str[0] + "_" + tk.str[3].str.replace(r"[AB]$", "", regex=True)       # a participant, as in the split check (make_numbers.py, splitcheck.person)
d["start"] = tk.str[-2].astype(float); d["dur"] = tk.str[-1].astype(float) - d["start"]
nrm = lambda x: " ".join(re.findall(r"[a-z]+", str(x).lower()))
for c in ("behaviour", "state"): d[c + "_n"] = d[c].map(nrm); d[c + "_w"] = d[c].fillna("").str.split().str.len()
S = {s: d[d.split == s] for s in SPL}
M = {s: ref.reindex(S[s].event_id)[L].fillna(False).to_numpy(bool) for s in SPL}; assert all(ref.reindex(S[s].event_id)[L[0]].notna().all() for s in SPL)
assert [len(S[s]) for s in SPL] == [3128, 820, 782]

# ------------------------------------------------------------------ counts per split and condition
X["ds.moments.all"] = cnt(len(d))
for s in SPL:
    X[f"ds.moments.{s}"] = cnt(len(S[s])); X[f"ds.participants.{s}"] = cnt(S[s].person.nunique()); X[f"ds.components.{s}"] = cnt(S[s].component_id.nunique())
    for c in ("improvised", "naturalistic"): X[f"ds.moments.{s}.{c}"] = cnt((S[s].condition == c).sum()); X[f"ds.components.{s}.{c}"] = cnt(S[s][S[s].condition == c].component_id.nunique())
    X[f"ds.dur.median.{s}"] = f1(S[s].dur.median()); X[f"ds.dur.p90.{s}"] = f1(S[s].dur.quantile(0.9))
X["ds.dur.median"] = f1(d.dur.median()); X["ds.dur.p90"] = f1(d.dur.quantile(0.9)); X["ds.dur.min"] = f1(d.dur.min()); X["ds.dur.max"] = f1(d.dur.max())
same_as("fd.hp.n_train", X["ds.moments.train"]); same_as("fd.test.events", X["ds.moments.test"]); same_as("fd.test.components", X["ds.components.test"])
same_as("splitcheck.person.train", X["ds.participants.train"]); same_as("splitcheck.person.test", X["ds.participants.test"])
assert not (set(S["train"].person) & set(S["test"].person)) and not (set(S["train"].component_id) & set(S["test"].component_id)) and not (set(S["train"].person) & set(S["val"].person))
X["ds.participants.all"] = cnt(d.person.nunique()); X["ds.components.all"] = cnt(d.component_id.nunique())
# the pooled values of the paper (make_numbers.py: all moments with frames)
fdf = d[d.has_frames]
for c in ("behaviour", "state"): same_as(f"fd.words.{c}.median", str(int(fdf[c + "_w"].median())))

# ------------------------------------------------------------------ cues
X["ds.cues.n"] = str(len(CUE_KEYS)); same_as("parser.n_cues", X["ds.cues.n"]); X["ds.cues.regions"] = str(len(ONTOLOGY)); assert [len(a) for a in ONTOLOGY.values()] == [6, 2, 7, 7, 8, 6]
for r, a in ONTOLOGY.items(): X[f"ds.cues.region.{r}"] = str(len(a))
C = {s: pd.Series(M[s].sum(0), CUE_KEYS) for s in SPL}
for s in SPL:
    srt = C[s].sort_values(ascending=False); X[f"ds.cues.seen.{s}"] = str(int((C[s] > 0).sum())); X[f"ds.cues.mentions.{s}"] = cnt(C[s].sum()); X[f"ds.cues.least.{s}"] = cnt(srt.iloc[-1]); X[f"ds.cues.most.{s}"] = cnt(srt.iloc[0])
    for k in (5, 10, 20): X[f"ds.cues.top{k}.{s}.pct"] = pct(srt.iloc[:k].sum() / srt.sum())
    n = M[s].sum(1); X[f"ds.cues.per_note.{s}.mean"] = f2(n.mean()); X[f"ds.cues.per_note.{s}.median"] = f1(np.median(n)); X[f"ds.cues.zero.{s}"] = cnt((n == 0).sum())
assert (C["train"] > 0).all() and (C["test"] > 0).all() and (C["val"] > 0).all()
same_as("cr.ref.all", X["ds.cues.per_note.test.mean"])
ctr = C["train"]; med = float(ctr.median()); X["ds.cues.median.train"] = f1(med)
FREQ = np.array([ctr[k] > med for k in CUE_KEYS]); RARE = ~FREQ; X["ds.cues.freq.n"] = str(FREQ.sum()); X["ds.cues.rare.n"] = str(RARE.sum())
X["ds.cues.freq.share.test.pct"] = pct(M["test"][:, FREQ].sum() / M["test"].sum()); X["ds.cues.rare.share.test.pct"] = pct(M["test"][:, RARE].sum() / M["test"].sum())
rho = pd.Series(ctr / ctr.sum()).corr(pd.Series(C["test"] / C["test"].sum()), method="spearman"); X["ds.cues.spearman.train_test"] = f2(rho)

# ------------------------------------------------------------------ notes
for c in ("behaviour", "state"):
    p = "beh" if c == "behaviour" else "state"
    tr = S["train"][c + "_n"]; trset = set(tr); vc = tr.value_counts()
    for s in SPL:
        x = S[s][c + "_n"]; X[f"ds.{p}.distinct.{s}"] = cnt(x.nunique()); X[f"ds.{p}.words.median.{s}"] = str(int(S[s][c + "_w"].median())); X[f"ds.{p}.words.mean.{s}"] = f1(S[s][c + "_w"].mean())
        X[f"ds.{p}.words.p90.{s}"] = str(int(S[s][c + "_w"].quantile(0.9)))
    X[f"ds.{p}.words.median"] = str(int(d[c + "_w"].median()))
    for s in ("val", "test"):
        x = S[s][c + "_n"]; X[f"ds.{p}.verbatim.{s}.n"] = cnt(x.isin(trset).sum()); X[f"ds.{p}.verbatim.{s}.pct"] = pct(x.isin(trset).mean()); X[f"ds.{p}.unseen.{s}.n"] = cnt((~x.isin(trset)).sum()); X[f"ds.{p}.unseen.{s}.pct"] = pct((~x.isin(trset)).mean())
    X[f"ds.{p}.top1.train.n"] = cnt(vc.iloc[0]); X[f"ds.{p}.top1.train.pct"] = pct(vc.iloc[0] / vc.sum()); X[f"ds.{p}.singletons.train.pct"] = pct((vc == 1).sum() / len(vc))
    for k in (10, 50): X[f"ds.{p}.top{k}.train.pct"] = pct(vc.iloc[:k].sum() / vc.sum())
    same_as(f"splitcheck.verbatim.{c}", re.sub(r"\D", "", X[f"ds.{p}.verbatim.test.n"])); same_as(f"splitcheck.verbatim.{c}.pct", X[f"ds.{p}.verbatim.test.pct"])
for k in ("beh", "state"): assert X[f"ds.{k}.unseen.test.n"].replace("{,}", "") == str(782 - int(X[f"ds.{k}.verbatim.test.n"]))
assert X["ds.state.distinct.train"] == "1{,}960" and X["ds.state.unseen.test.n"] == "522" and X["ds.beh.verbatim.test.n"] == "7"      # C_diversity_output.txt

# ------------------------------------------------------------------ rare cues: exploratory (frequent and rare cues, blank-frame control against body-frame model)
FAM = {"vl2": {"blank": ["r1blank_rot0_eval", "r1blank_s43_rot0_eval", "r1blank_s44_rot0_eval"], "body": ["r1g_rot0_eval", "r1g_s43_rot0_eval", "r1g_s44_rot0_eval"]},
       "gemma": {"blank": ["g31blank_rot0_eval", "g31blank_s43_rot0_eval", "g31blank_s44_rot0_eval"], "body": ["g31body_rot0_eval", "g31body_s43_rot0_eval", "g31body_s44_rot0_eval"]}}
def rare_analysis() -> dict | None:
    if not all((RES / t / "gen_cues.parquet").exists() for m in FAM.values() for ts in m.values() for t in ts): return None
    test = sorted(S["test"].event_id); Tm = ref.reindex(test)[L].fillna(False).to_numpy(bool); comp = data.set_index("event_id").component_id.reindex(test).to_numpy()
    rng = np.random.default_rng(0); comps = np.unique(comp); cidx = {c: np.where(comp == c)[0] for c in comps}      # as scripts/extra_summaries.py
    draws = [np.concatenate([cidx[c] for c in rng.choice(comps, len(comps))]) for _ in range(2000)]; allix = np.arange(len(test))
    def bci(stat): v = [stat(x) for x in draws]; return [float(stat(allix)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    def per_run(tag):
        g = pd.read_parquet(RES / tag / "gen_cues.parquet").drop_duplicates("event_id", keep="last").set_index("event_id").reindex(test); H = g[L].fillna(False).to_numpy(bool)   # as score_vl2.per_event
        o = {"tp": (H & Tm).sum(1).astype(float), "fp": (H & ~Tm).sum(1).astype(float), "fn": (~H & Tm).sum(1).astype(float)}
        for nm, m in (("freq", FREQ), ("rare", RARE)): o["tp_" + nm] = (H & Tm)[:, m].sum(1).astype(float)
        return o
    nref = {nm: Tm[:, m].sum(1).astype(float) for nm, m in (("freq", FREQ), ("rare", RARE))}; out = {"n_ref": {k: int(v.sum()) for k, v in nref.items()}}
    for mod, fam in FAM.items():
        P = {f: [per_run(t) for t in ts] for f, ts in fam.items()}
        def f1_(r, ix): tp, fp, fn = (r[k][ix].sum() for k in ("tp", "fp", "fn")); p = tp / max(1, tp + fp); q = tp / max(1, tp + fn); return 2 * p * q / (p + q) if p + q else 0.0
        out[mod] = {"overall_F1_mean": {f: float(np.mean([f1_(r, allix) for r in P[f]])) for f in P}, "overall_F1_runs": {f: [float(f1_(r, allix)) for r in P[f]] for f in P}}
        rec = lambda f, g, ix: float(np.mean([r["tp_" + g][ix].sum() / nref[g][ix].sum() for r in P[f]]))
        for g in ("freq", "rare"):
            out[mod][g] = {"blank": rec("blank", g, allix), "body": rec("body", g, allix), "diff": bci(lambda ix, g=g: rec("body", g, ix) - rec("blank", g, ix)),
                           "runs_blank": [float(r["tp_" + g].sum() / nref[g].sum()) for r in P["blank"]], "runs_body": [float(r["tp_" + g].sum() / nref[g].sum()) for r in P["body"]]}
    return out
RA = rare_analysis()
if RA:
    for mod, (kb, kc) in {"vl2": ("body", "blank"), "gemma": ("gbody", "gblank")}.items():     # cross-check against the paper: mean over the three runs of the overall cue F1
        if mod == "vl2": same_as("xs.body.cue_F1_llm.mean", f3(RA[mod]["overall_F1_mean"]["body"])); same_as("xs.blank.cue_F1_llm.mean", f3(RA[mod]["overall_F1_mean"]["blank"]))
        else: assert f3(RA[mod]["overall_F1_mean"]["body"]) == N_OLD["sx.gbody-body.cue_F1_llm.a"] and f3(RA[mod]["overall_F1_mean"]["blank"]) == N_OLD["sx.gblank-blank.cue_F1_llm.a"]; CHECKED["sx.gbody-body.cue_F1_llm.a"] = N_OLD["sx.gbody-body.cue_F1_llm.a"]; CHECKED["sx.gblank-blank.cue_F1_llm.a"] = N_OLD["sx.gblank-blank.cue_F1_llm.a"]
    assert f3(RA["vl2"]["overall_F1_runs"]["body"][0]) == "0.240" and f3(RA["vl2"]["overall_F1_runs"]["blank"][0]) == "0.180"
    X["ds.rare.refs.freq"] = cnt(RA["n_ref"]["freq"]); X["ds.rare.refs.rare"] = cnt(RA["n_ref"]["rare"])
    for mod in ("vl2", "gemma"):
        for g in ("freq", "rare"):
            r = RA[mod][g]; X[f"ds.rare.{mod}.{g}.blank"] = f3(r["blank"]); X[f"ds.rare.{mod}.{g}.body"] = f3(r["body"]); X[f"ds.rare.{mod}.{g}.d"], X[f"ds.rare.{mod}.{g}.lo"], X[f"ds.rare.{mod}.{g}.hi"] = (sg3(v) for v in r["diff"])
    cell = lambda r: f"${r['diff'][0]:+.3f}$ \\tci{{[${r['diff'][1]:+.3f}$, ${r['diff'][2]:+.3f}$]}}"
    row = lambda nm, mod: f"{nm} & {RA[mod]['freq']['blank']:.3f} & {RA[mod]['freq']['body']:.3f} & {cell(RA[mod]['freq'])} & {RA[mod]['rare']['blank']:.3f} & {RA[mod]['rare']['body']:.3f} & {cell(RA[mod]['rare'])} \\\\"
    (T / "tables/data_rare_cues.tex").write_text("% GENERATED by scripts/make_data_stats.py -- do not edit\n\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{Frequent cues (" + X["ds.cues.freq.n"] + ")} & \\multicolumn{3}{c}{Rare cues (" + X["ds.cues.rare.n"] + ")} \\\\\n"
        "Model & Blank & Body & Body $-$ blank & Blank & Body & Body $-$ blank \\\\\n\\midrule\n" + row("VideoLLaMA2-7B", "vl2") + "\n" + row("Gemma 4 31B", "gemma") + "\n\\botrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ number file
hdr = "% GENERATED by scripts/make_data_stats.py from pipeline/manifests/{facedyn_data,facedyn_split,cues_3pv}.parquet and results/vl2/<run>/gen_cues.parquet -- do not edit\n\\makeatletter\n"
(T / "numbers_data.tex").write_text(hdr + "".join(f"\\@namedef{{num@{k}}}{{{v}}}\n" for k, v in sorted(X.items())) + "\\makeatother\n")

# ------------------------------------------------------------------ table
def trow(label, vals): return label + " & " + " & ".join(vals) + " \\\\"
sc = lambda key, **kw: [X[key.format(s=s)] for s in SPL]
rows = [trow("Moments", sc("ds.moments.{s}")), trow("Participants", sc("ds.participants.{s}")), trow("Components", sc("ds.components.{s}")), trow("\\quad improvised moments", sc("ds.moments.{s}.improvised")), trow("\\quad naturalistic moments", sc("ds.moments.{s}.naturalistic")),
        trow("Median duration of a moment (s)", sc("ds.dur.median.{s}")), "\\midrule",
        trow("Cues per behaviour note (mean)", sc("ds.cues.per_note.{s}.mean")), trow("Words per behaviour note (median)", sc("ds.beh.words.median.{s}")), trow("Words per state note (median)", sc("ds.state.words.median.{s}")),
        trow("Distinct behaviour notes", sc("ds.beh.distinct.{s}")), trow("Distinct state notes", sc("ds.state.distinct.{s}")),
        trow("Behaviour notes seen verbatim in training", ["--", "--", f"{X['ds.beh.verbatim.test.n']} ({X['ds.beh.verbatim.test.pct']}\\%)"]),
        trow("State notes seen verbatim in training", ["--", "--", f"{X['ds.state.verbatim.test.n']} ({X['ds.state.verbatim.test.pct']}\\%)"])]
(T / "tables/data_stats.tex").write_text("% GENERATED by scripts/make_data_stats.py -- do not edit\n\\begin{tabular}{lrrr}\n\\toprule\n & Training & Validation & Test \\\\\n\\midrule\n" + "\n".join(rows).replace("\\midrule\n", "\\midrule\n") + "\n\\botrule\n\\end{tabular}\n")
# "median duration" uses one decimal; the table has no other decimals except the cue mean

# ------------------------------------------------------------------ figure
REG = list(ONTOLOGY); RCOL = {"head": BLUE, "brows": "#1b3a6b", "eyes": "#2f9e6b", "mouth": ORANGE, "hands": "#b996db", "posture": "#b08a00"}
RHATCH = {"head": None, "brows": None, "eyes": "//////", "mouth": "xxxxx", "hands": None, "posture": "......"}      # colour and texture: regions stay distinguishable in grey
lab = lambda k: {"hands_hands_still": "hands still", "mouth_mouth_open": "mouth open", "posture_still": "posture still"}.get(k, k.split("_", 1)[1].replace("_", " "))
region_of = {f"{r}_{a}": r for r, acts in ONTOLOGY.items() for a in acts}; assert all(k in region_of for k in CUE_KEYS)
order = list(C["train"].sort_values(ascending=False, kind="stable").index); sh = {s: C[s] / C[s].sum() * 100 for s in ("train", "test")}
fig = plt.figure(figsize=(174 * MM, 62 * MM)); gs = fig.add_gridspec(1, 4, width_ratios=[2.5, 1.0, 0.85, 0.85], left=0.042, right=0.995, top=0.915, bottom=0.255, wspace=0.42)
ax = fig.add_subplot(gs[0]); x = np.arange(len(order))
for x_, k in zip(x, order): ax.bar(x_, sh["train"][k], 0.74, color=RCOL[region_of[k]], hatch=RHATCH[region_of[k]], edgecolor="white" if RHATCH[region_of[k]] else RCOL[region_of[k]], zorder=2, lw=0)
ax.plot(x, [sh["test"][k] for k in order], "o", ms=3.0, mfc="white", mec=K, mew=0.7, zorder=3, ls="none")
ax.set_xlim(-0.8, len(order) - 0.2); ax.set_ylim(0, 8.6); ax.set_xticks(x); ax.set_xticklabels([lab(k) for k in order], rotation=90, fontsize=6.1, ha="center", va="top")
ax.tick_params(axis="x", length=0, pad=1.5); ax.set_ylabel("% of cue mentions", fontsize=8.5, labelpad=2); ax.tick_params(axis="y", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Share of each cue", fontsize=9, loc="left", pad=4, fontweight="semibold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=RCOL[r], hatch=RHATCH[r], edgecolor="white" if RHATCH[r] else RCOL[r], lw=0, label=r) for r in REG] + [plt.Line2D([], [], marker="o", ls="none", ms=3.4, mfc="white", mec=K, mew=0.7, label="test")], loc="upper right", ncol=2, frameon=False, fontsize=7.2, handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelspacing=0.25, borderaxespad=0.1)
# (b) cumulative coverage
ax = fig.add_subplot(gs[1]); cov = {}
for nm, s, col, mk in (("cues, training", "train", BLUE, "o"), ("cues, test", "test", BLUE, None)):
    v = np.sort(C[s].to_numpy())[::-1].cumsum() / C[s].sum() * 100; cov[nm] = v.tolist(); ax.plot(np.arange(1, len(v) + 1), v, color=col, lw=1.4 if s == "train" else 1.0, ls="-" if s == "train" else (0, (2.5, 1.5)), zorder=3)
vcs = {s: S[s].state_n.value_counts() for s in ("train", "test")}
for nm, s, ls in (("state notes, training", "train", "-"), ("state notes, test", "test", (0, (2.5, 1.5)))):
    v = vcs[s].to_numpy().cumsum() / vcs[s].sum() * 100; cov[nm] = v.tolist(); ax.plot(np.arange(1, len(v) + 1), v, color=ORANGE, lw=1.4 if s == "train" else 1.0, ls=ls, zorder=3)
ax.set_xscale("log"); ax.set_xlim(1, 2300); ax.set_ylim(0, 102); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"]); ax.tick_params(labelsize=8); ax.set_yticks([0, 25, 50, 75, 100]); ax.minorticks_off()
ax.set_xlabel("k most frequent", fontsize=8.0, labelpad=2); ax.set_ylabel("% covered", fontsize=8.5, labelpad=2); ax.grid(color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Coverage", fontsize=9, loc="left", pad=4, fontweight="semibold")
ax.text(62, 86, "36 cues", fontsize=8, color=BLUE, va="center", ha="left", fontweight="semibold"); ax.text(1.25, 52, "distinct\nstate notes", fontsize=8, color=ORANGE, va="center", ha="left", fontweight="semibold", linespacing=0.95)
ax.plot([], [], color=G, lw=1.4, label="training"); ax.plot([], [], color=G, lw=1.0, ls=(0, (2.5, 1.5)), label="test"); ax.legend(loc="lower right", frameon=False, fontsize=7.4, handlelength=1.8, handletextpad=0.5, borderaxespad=0.1, labelspacing=0.25)
# (c) test items seen in training
ax = fig.add_subplot(gs[2]); seen_cue = float(np.isin(np.where(M["test"])[1], np.where(ctr > 0)[0]).mean()) * 100
bars = [("Cue\nmentions", seen_cue), ("State\nnotes", float(X["ds.state.verbatim.test.pct"])), ("Behaviour\nnotes", float(X["ds.beh.verbatim.test.pct"]))]; yy = np.arange(len(bars))
ax.barh(yy, [100] * 3, 0.56, color=BAND, zorder=1, lw=0, edgecolor="none"); ax.barh(yy, [b[1] for b in bars], 0.56, color=BLUE, zorder=2, lw=0)
for y_, (nm, v) in zip(yy, bars): ax.text(min(v + 3, 70) if v < 50 else v - 3, y_, f"{v:.0f}%" if v >= 99.5 else f"{v:.1f}%", va="center", ha="left" if v < 50 else "right", fontsize=7.8, color=K if v < 50 else "white", fontweight="semibold")
ax.set_yticks(yy); ax.set_yticklabels([b[0] for b in bars], fontsize=8); ax.set_ylim(2.6, -0.6); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", length=0)
ax.set_xlabel("% in training", fontsize=8.0, labelpad=2); ax.set_title("(c) Seen in training", fontsize=9, loc="left", pad=4, fontweight="semibold"); ax.spines["left"].set_visible(False)
# (d) moments per split and condition
ax = fig.add_subplot(gs[3]); xs = np.arange(3); bot = np.zeros(3); DD = {}
for c, col, hat in (("improvised", BLUE, None), ("naturalistic", ORANGE, "////")):
    v = np.array([(S[s].condition == c).sum() for s in SPL], float); DD[c] = v.tolist(); ax.bar(xs, v, 0.62, bottom=bot, color=col, hatch=hat, edgecolor="white" if hat else col, lw=0, zorder=2, label=c); bot += v
for x_, s in zip(xs, SPL): ax.text(x_, bot[x_] + 50, cnt(len(S[s])).replace("{,}", ","), ha="center", va="bottom", fontsize=7.8, fontweight="semibold")
ax.set_xticks(xs); ax.set_xticklabels(["train", "val.", "test"], fontsize=8); ax.set_ylim(0, 4600); ax.set_yticks([0, 1000, 2000, 3000]); ax.set_yticklabels(["0", "1,000", "2,000", "3,000"]); ax.tick_params(axis="y", labelsize=8); ax.grid(axis="y", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
ax.set_title("(d) Moments", fontsize=9, loc="left", pad=4, fontweight="semibold")
ax.legend(loc="upper right", frameon=False, fontsize=7.2, handlelength=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)
fig.canvas.draw(); ticks = sorted({t.get_text().replace("\u2212", "-") for a in fig.axes for t in list(a.get_xticklabels()) + list(a.get_yticklabels())})
fig.savefig(OUT / "Fig_data.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT / "Fig_data.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
(OUT / "Fig_data_data.json").write_text(json.dumps({"a_cue_share_pct": {"order": order, "region": [region_of[k] for k in order], "train": [float(sh["train"][k]) for k in order], "test": [float(sh["test"][k]) for k in order]},
    "b_cumulative_coverage_pct_by_k": cov, "c_test_items_seen_in_training_pct": {b[0].replace("\n", " "): b[1] for b in bars}, "d_moments_by_split_and_condition": {"splits": list(SPL), **DD}, "_axis_ticks": ticks}, indent=1))

# ------------------------------------------------------------------ report
for k in sorted(X): print(k.ljust(40), X[k])
print("\nasserted equal to the paper's keys:"); [print("  ", k.ljust(36), v) for k, v in sorted(CHECKED.items())]
if RA: print("\nrare-cue analysis:", json.dumps({m: {g: RA[m][g] for g in ("freq", "rare")} for m in ("vl2", "gemma")}, indent=1)); print({m: RA[m]["overall_F1_mean"] for m in ("vl2", "gemma")})
else: print("rare-cue analysis skipped: gen_cues.parquet missing")
