#!/usr/bin/env python3
"""Layout of the generated tables for the themed submission. No number is typed or changed: every cell is copied from the table that
pipeline/paper/make_tables.py generated (tagged copy in draft_v2.4/tex/tables) or from the output of scripts/make_sub_tables.py.
  1. intervals and ranges are wrapped in \\tci{...} (set smaller and grey by the theme), so that the estimates stand out and the tables
     can be set at a readable size;
  2. fd_backbone.tex is laid out in two stacked panels with the same rows, (a) state and (b) behaviour, like the main table;
  3. the long row labels of fd_ablation.tex are shortened (the caption carries the detail).
scripts/check_numbers.py compares the result cell by cell with the tagged tables.     python3 scripts/style_tables.py"""
from __future__ import annotations
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent; T = REPO / "tex/tables"; TAG = REPO / "generated/tex/tables"
NUM = r"(?:\$?[+\-]?\d\.\d+\$?|\d\.\d+)"
CI = re.compile(r"(?<!\{)(\[\$?[+\-]?\d[^\[\]{}]*\]|\(" + r"\d\.\d+--\d\.\d+" + r"\))")
SKIP = {"design", "prompt_box", "fd_main_shaded", "fd_bench_short_shaded", "fd_backbone_shaded", "fd_qual_success", "fd_qual_success_id", "fd_qual", "fd_qual_main", "fd_qual_rest", "fd_qual2a", "fd_qual2b", "fd_qual_idlist", "fd_qual2_idlist", "app_prompts", "app_prompts_or", "fd_examples"}
ABL = {"\\quad + the body frames a second time (control)": "\\quad + body frames again (control)",
       "\\quad + face stream, tracked, connector trained": "\\quad + tracked stream, connector trained",
       "\\quad + FaceXFormer tokens (image model, tracked face frames)": "\\quad + FaceXFormer tokens",
       "\\quad + OmniHead tokens (video model, head track)": "\\quad + OmniHead tokens",
       "Tuned, body frames, large adapter, three epochs": "Tuned, body frames, large adapter"}

# one name per model in every table: row labels of the generated tables that differ from the names of the text (no number is touched;
# scripts/check_numbers.py undoes this renaming before it compares the cells with the tagged tables)
ROWS = {"\\quad + tracked face frames &": "\\quad + face stream, tracked &", "\\quad + face encoder &": "\\quad + FaceXFormer tokens &",
        "\\quad + tracked face through a face encoder &": "\\quad + FaceXFormer tokens &",
        # labels as the authors set them in the export of 8 December 2026 (which rows are means over three runs is said in the captions)
        " (seed averages) &": " &"}
# the naming of the supervisor revision of 9 December 2026 (plan/supervisor_revision/RULES.md): "letter readout" is option choice, "likelihood readout"
# is likelihood choice, "state match" is generated-state match, "answer start" is answer prefix, "mass on letters" is option mass, 2AFC is two-choice.
# Every rule is idempotent (the tables are styled in place), and scripts/check_numbers.py applies the same renaming to the tagged tables.
RELABEL = [(r"State 2AFC, letter", "State discr., option choice"), (r"State 2AFC, likelihood", "State discr., likelihood choice"),
           (r"(?<![-\w])State match", "Generated-state match"), (r"(?<![-\w])state match", "generated-state match"),
           (r"Mass on letters", "Option mass"), (r"(?<=& )Likelihood(?= (?:&|\\\\))", "Likelihood choice"),
           (r"Question of the letter readout", "Question of option choice"), (r"the reader with the letter readout", "the reader with option choice"),
           (r"letter readout with the answer start", "option choice with the answer prefix"),
           (r"2AFC (\d)", r"State discr. \1"), (r"2AFC, (main|second|third) draw", r"Two-choice, \1 draw")]
def rows(s: str) -> str:
    for a, b in ROWS.items(): s = s.replace(a, b)
    for a, b in RELABEL: s = re.sub(a, b, s)
    return s

relabel = rows

def tci(s: str) -> str:
    return CI.sub(lambda m: "\\tci{" + m.group(1) + "}", s)

DIFF = re.compile(r"(?<!\\tbf\{)(\$[+\-]\d+\.\d+\$) (\\tci\{\[\$([+\-]\d+\.\d+)\$, \$([+\-]\d+\.\d+)\$\]\})")
def bold(s: str) -> str:
    """a paired difference whose 95% interval excludes zero is set in bold"""
    def f(m):
        lo, hi = float(m.group(3)), float(m.group(4)); return ("\\tbf{" + m.group(1) + "} " if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else m.group(1) + " ") + m.group(2)
    return DIFF.sub(f, s)

def best(s: str) -> str:
    """benchmark table: the highest value of each measure column among the rows is set in bold"""
    L = s.split("\n"); rows = [(i, [c.strip() for c in l.rstrip()[:-2].split(" & ")]) for i, l in enumerate(L) if l.rstrip().endswith("\\\\") and "&" in l and re.search(r"& (?:\\tbf\{)?\d\.\d+", l)]
    for _, r in rows:                                   # the table is styled in place: marks of an earlier run are removed first
        for c in range(2, len(r)): r[c] = re.sub(r"^\\tbf\{(\d\.\d+)\}", r"\1", r[c])
    for c in range(2, max(len(r) for _, r in rows)):
        vals = [(float(re.match(r"(?:\\tbf\{)?(\d\.\d+)", r[c]).group(1)), i) for i, r in rows if c < len(r) and re.match(r"(?:\\tbf\{)?\d\.\d+", r[c])]
        if not vals: continue
        top = max(v for v, _ in vals)
        for v, i in vals:
            if v == top:
                r = dict(rows)[i]
                if not r[c].startswith("\\tbf{"): r[c] = re.sub(r"^(\d\.\d+)", r"\\tbf{\1}", r[c])
    for i, r in rows: L[i] = " & ".join(r) + " \\\\"
    return "\n".join(L)

def cells(l: str) -> list[str]:
    return [c.strip() for c in l.rstrip()[:-2].split(" & ")]

def backbone(src: str) -> str:
    """Model | Seeds | letter | mass | likelihood | cue F1 | TEM | event F   ->   two panels of Model | Seeds | three measures."""
    L = src.split("\n"); rows = [l for l in L if l.rstrip().endswith("\\\\") and "&" in l]; head, body = cells(rows[0]), [cells(r) for r in rows[1:]]
    head = [relabel(h) for h in head]; assert head == ["Model or difference", "Seeds", "State discr., option choice", "Option mass", "Likelihood", "Cue F1", "TEM", "Event F"], head
    seq = [l for l in L if (l.rstrip().endswith("\\\\") and "&" in l) or l.startswith("\\midrule")][2:]      # after the header row and its rule
    head[1] = "Runs"                                    # the authors' word for the column (export of 8 December 2026)
    out = ["% GENERATED by scripts/style_tables.py from the generated fd_backbone.tex (two panels, same cells) -- do not edit", "\\begin{tabular}{lrlll}", "\\toprule"]
    for title, cols in (("(a) State", (2, 3, 4)), ("(b) Behaviour", (5, 6, 7))):
        if title.startswith("(b)"): out.append("\\midrule")
        out += ["\\multicolumn{5}{l}{\\textit{" + title + "}} \\\\", " & ".join([head[0], head[1]] + [head[c] for c in cols]) + " \\\\", "\\midrule"]
        for l in seq:
            if l.startswith("\\midrule"): out.append("\\midrule"); continue
            c = cells(l); out.append(" & ".join([c[0], c[1]] + [c[i] for i in cols]) + " \\\\")
    return "\n".join(out + ["\\botrule", "\\end{tabular}"]) + "\n"

def qual(src: str) -> str:
    """qualitative tables: the colour markup of the generator becomes two macros that the theme sets as highlights; row labels as tags"""
    for _ in range(2):
        src = re.sub(r"\\textcolor\{qblue\}\{\\textbf\{([^{}]*)\}\}", r"\\qhit{\1}", src); src = re.sub(r"\\textcolor\{qverm\}\{\\uline\{([^{}]*)\}\}", r"\\qmiss{\1}", src)
    out = []
    for l in src.split("\n"):
        m = re.match(r"^((?:\\quad )?[A-Z+][^&\\]*?) & (\\textit\{B:\}.*)$", l)
        if m: l = ("\\qobs{" if m.group(1).startswith("Observer") else "\\qsys{") + m.group(1) + "} & " + m.group(2)
        out.append(l)
    return "\n".join(out).replace("\\textit{B:}", "\\qpart{B}").replace("\\textit{S:}", "\\qpart{S}")

def ablation(src: str) -> str:
    n = 0
    for a, b in ABL.items():
        assert a + " &" in src, a; src = src.replace(a + " &", b + " &"); n += 1
    return src.replace("% GENERATED by paper/make_tables.py -- do not edit", "% GENERATED by paper/make_tables.py; row labels shortened by scripts/style_tables.py -- do not edit")

LEVEL = re.compile(r"^(?:\\tbf\{)?(\d\.\d+)\}?$")
def shaded(src: str) -> str:
    """the table of the main text: intervals and ranges removed (they are in the full table of the appendix), and every value of a model shaded from the
    lowest (light) to the highest (dark) value of its column, separately in each panel"""
    L = re.sub(r" ?\\tci\{[^{}]*\}", "", src).split("\n"); blocks, cur = [], []
    for i, l in enumerate(L):
        if l.startswith("\\multicolumn") and "textit{(" in l and cur: blocks.append(cur); cur = []
        if l.rstrip().endswith("\\\\") and "&" in l: cur.append(i)
    blocks.append(cur)
    for rows in blocks:
        C = {i: [c.strip() for c in L[i].rstrip()[:-2].split(" & ")] for i in rows}
        for c in range(1, max(len(v) for v in C.values())):
            vals = {i: float(LEVEL.match(v[c]).group(1)) for i, v in C.items() if c < len(v) and LEVEL.match(v[c])}
            if len(vals) < 3 or max(vals.values()) == min(vals.values()): continue
            lo, hi = min(vals.values()), max(vals.values())
            for i, x in vals.items(): C[i][c] = "\\cellcolor{thblue!%d}" % round(6 + 34 * (x - lo) / (hi - lo)) + C[i][c]
        for i, v in C.items(): L[i] = " & ".join(v) + " \\\\"
    return "\n".join(L).replace("-- do not edit", "; shaded version without intervals for the main text (scripts/style_tables.py) -- do not edit", 1)

# ---- the two tables of the main text in the layout that the authors gave them in the export of 8 December 2026: no intervals (they are in the
# full tables of the appendix), no shading, right-aligned numbers, a heading for each group of rows, every row on two source lines.
PLAIN_HEAD = {"State discr., option choice": "Option choice", "State discr., likelihood choice": "Likelihood choice", "Model or difference": "Model or baseline", "Model": "Model or baseline"}
PLAIN_PANEL = {"(a) State": "(a) Observer-attributed state", "(b) Behaviour": "(b) Observer-cited behaviour"}
BENCH_ROWS = {"VideoLLaMA2-7B, tuned on blank frames (control)": "Blank frames (control)", "VideoLLaMA2-7B, tuned (body frames)": "Body frames", "\\quad + face stream, tracked": "\\quad + tracked face stream"}
def _row(c: list[str]) -> str:
    return c[0] + "\n  & " + " & ".join(c[1:]).rstrip() + " \\\\"

def plain_main(src: str) -> str:
    L = re.sub(r" ?\\tci\{[^{}]*\}", "", src).split("\n"); out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule"]; first = True; in_diff = False
    for l in L:
        m = re.match(r"\\multicolumn\{5\}\{l\}\{\\textit\{(\([ab]\) [A-Za-z]+)\}\} \\\\", l)
        if m:
            if not first and out[-1] != "\\midrule": out.append("\\midrule")
            out.append("\\multicolumn{5}{@{}l}{\\textbf{" + PLAIN_PANEL[m.group(1)] + "}} \\\\"); first = False; in_diff = False; head = True; continue
        if l.startswith("\\midrule"):
            if out[-1] != "\\midrule" and not out[-1].startswith("\\multicolumn{5}{@{}l}{\\textbf"): out.append("\\midrule")
            continue
        if l.rstrip().endswith("\\\\") and "&" in l:
            c = cells(l)
            if c[0] in PLAIN_HEAD: out.append(_row([PLAIN_HEAD[c[0]]] + [PLAIN_HEAD.get(x, x) for x in c[1:]])); continue
            if "$-$" in c[0] and not in_diff: out.append("\\multicolumn{5}{@{}l}{\\textit{Paired differences}} \\\\"); in_diff = True
            out.append(_row(c))
    return "\n".join(out + ["\\botrule", "\\end{tabular}"]) + "\n"

def plain_bench(src: str) -> str:
    L = re.sub(r" ?\\tci\{[^{}]*\}", "", src).split("\n"); groups = iter(["Text-only baselines", "Open models without tuning", "Tuned VideoLLaMA2-7B"])
    out = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", "& \\multicolumn{3}{c}{Behaviour description}", "& \\multicolumn{1}{c}{Attributed state} \\\\"]
    for l in L:
        if l.startswith("\\midrule"):
            if out[-1] != "\\midrule": out.append("\\midrule")   # the rule under the header row is written with the header
            out.append("\\multicolumn{5}{@{}l}{\\textit{" + next(groups) + "}} \\\\"); continue
        if l.rstrip().endswith("\\\\") and "&" in l:
            c = cells(l); c = [c[0]] + c[2:]                    # the column "Tuned" is replaced by the group headings
            if c[0] in PLAIN_HEAD: out += [" & ".join([PLAIN_HEAD[c[0]]] + c[1:]) + " \\\\", "\\midrule"]; continue
            out.append(_row([BENCH_ROWS.get(c[0], c[0])] + c[1:]))
    return "\n".join(out + ["\\botrule", "\\end{tabular}"]) + "\n"

def same_tokens(a: str, b: str) -> bool:
    """two table sources are the same LaTeX: equal after comment lines are dropped and white space is removed"""
    f = lambda s: re.sub(r"\s+", "", "\n".join(l for l in s.split("\n") if not l.lstrip().startswith("%")))
    return f(a) == f(b)

if __name__ == "__main__":
    done = []
    for f in sorted(T.glob("*.tex")):
        if f.stem in SKIP: continue
        tagged = TAG / f.name
        s = tagged.read_text() if tagged.exists() else f.read_text()      # tables of make_sub_tables.py have no tagged copy: styled in place
        if f.stem == "fd_backbone": s = backbone(s)
        if f.stem == "fd_ablation": s = ablation(s)
        s2 = bold(tci(s))
        s2 = rows(s2)
        if f.stem == "fd_bench_short": s2 = best(s2)
        if s2 != f.read_text(): f.write_text(s2); done.append(f.stem)
    for n in ("app_prompts", "app_prompts_or"):      # copies of the tagged tables, with the naming of the revision of 9 December 2026
        f = T / f"{n}.tex"; s2 = rows((TAG / f.name).read_text() if (TAG / f.name).exists() else f.read_text())
        if f.exists() and s2 != f.read_text(): f.write_text(s2); done.append(n)
    for n in ("fd_qual_main", "fd_qual_rest", "fd_qual2a", "fd_qual2b"):
        f = T / f"{n}.tex"; s2 = qual(f.read_text())
        if s2 != f.read_text(): f.write_text(s2); done.append(n)
    f = T / "fd_backbone_shaded.tex"; s2 = shaded((T / "fd_backbone.tex").read_text())
    if not f.exists() or s2 != f.read_text(): f.write_text(s2); done.append("fd_backbone_shaded")
    for n, fn in (("fd_main", plain_main), ("fd_bench_short", plain_bench)):      # the file keeps its name (..._shaded) because the sections load it by that name
        f = T / f"{n}_shaded.tex"; s2 = fn((T / f"{n}.tex").read_text())
        if not f.exists() or not same_tokens(s2, f.read_text()): f.write_text(s2); done.append(n + "_shaded")
    print("styled:", ", ".join(done) or "nothing to do")
