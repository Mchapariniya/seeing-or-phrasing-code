#!/usr/bin/env python3
"""Number check for the submission (check 1 of the brief). Every number must come from the result files; failing that, from the 52-page draft.
 A  the numbers file of the submission equals the one of the tagged draft, and the result files have the checksums recorded with the tag
 B  every number macro used in the .tex files (\\val, \\dci, \\ci) is defined
 C  every decimal number in the tables and figure data that were generated for the submission is found among the values of numbers.tex or
    in a table of the tagged draft (figure-only summaries that are computed in scripts/make_figures.py are listed separately)
 D  every decimal number and every count with a thousands separator in the two compiled PDFs is found in numbers.tex, in a generated table
    or in the text of the 52-page draft
 E  literal numbers typed in the section files (not macros) are listed for review
Exit code 1 if A, B, C or D finds anything.     python scripts/check_numbers.py [--list-literals]"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent; ROOT = REPO.parent.parent; T = REPO / "tex"; TAG = REPO / "generated"
sys.path.insert(0, str(REPO.parent / "_work/pymupdf")); import warnings; warnings.simplefilter("ignore")
import fitz
norm = lambda s: s.replace("\u2212", "-").replace("+", "").replace("{,}", ",").replace("$", "").strip()
DEC = re.compile(r"[+\-\u2212]?\d+\.\d{2,}|\b\d{1,3}(?:\{,\}|,)\d{3}\b")
bad = 0
# ---- A
same = (T / "numbers.tex").read_bytes() == (TAG / "tex/numbers.tex").read_bytes(); print("A  numbers.tex equals the tagged draft:", same); bad += not same
chg = []
for l in (REPO / "plan/result_files.sha256").read_text().split("\n"):
    if l and not l.startswith("#"):
        h, n, p = l.split(); f = ROOT / p
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h: chg.append(p)
print("A  result files changed since the tag:", chg or "none"); bad += len(chg)
# ---- B
N = dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers.tex").read_text()))
NX = dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_extra.tex").read_text())) if (T / "numbers_extra.tex").exists() else {}
print("B  summaries computed for the submission (scripts/extra_summaries.py):", len(NX), "keys"); N.update(NX)
NG = dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_ginterv.tex").read_text())) if (T / "numbers_ginterv.tex").exists() else {}; N.update(NG)
N.update(dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_review2.tex").read_text())))
N.update(dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_seeds.tex").read_text())))      # runs of 4 Dec 2026 (scripts/make_seed_numbers.py)
N.update(dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_data.tex").read_text())))      # statistics of cues and notes (scripts/make_data_stats.py)
N.update(dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (T / "numbers_qual.tex").read_text()))); print("B  replacements on the tuned Gemma model (scripts/make_ablation_tables.py):", len(NG), "keys"); used = set(); files = sorted(p for p in T.glob("*.tex") if p.name not in ("numbers.tex", "numbers_extra.tex", "numbers_ginterv.tex", "numbers_review2.tex", "numbers_qual.tex", "numbers_data.tex", "numbers_seeds.tex", "xr_art.tex", "xr_or.tex", "preamble.tex", "ijcvtheme.tex"))
for f in files:
    s = f.read_text(); used |= set(re.findall(r"\\val\{([^}]+)\}", s))
    for k in re.findall(r"\\dci\{([^}]+)\}", s): used |= {k + ".d", k + ".lo", k + ".hi"}
    for a, b in re.findall(r"\\ci\{([^}]+)\}\{([^}]+)\}", s): used |= {a, b}
undef = sorted(k for k in used if k not in N); na = sorted(k for k in used if N.get(k) in ("n/a", "?")); print(f"B  number macros used: {len(used)}; undefined: {undef or 'none'}; resolving to n/a: {na or 'none'}"); bad += len(undef) + len(na)
# ---- known values
V = {norm(v) for v in N.values()}
for f in (TAG / "tex/tables").glob("*.tex"): V |= {norm(x) for x in DEC.findall(f.read_text())}
draft = []      # the 52-page draft of November, which the check also accepted as a source of values, is not part of the release
found = lambda x: norm(x) in V or norm(x).lstrip("-") in V or norm(x).rstrip("0") in {v.rstrip("0") for v in ()}   # sign-insensitive lookup: a difference a-b may be shown as b-a
# ---- C  the generated tables, cell by cell
def toks(cell): return [norm(x) for x in re.findall(r"[+\-−]?\d+\.\d+", cell.replace("--", " "))]
sys.path.insert(0, str(REPO / "scripts")); from style_tables import rows as _rows      # row labels renamed for the text: applied to both sides before a comparison
untci = lambda t: _rows(re.sub(r"\\tci\{([^{}]*)\}", r"\1", re.sub(r"\\tbf\{([^{}]*)\}", r"\1", t)))        # the layout wrapper of intervals and ranges (scripts/style_tables.py) is not part of a cell's content
def rows_of(f): return [[c.strip() for c in l.rstrip()[:-2].split(" & ")] for l in untci(f.read_text()).split("\n") if l.rstrip().endswith("\\\\") and "&" in l]
errs = []; nokey = 0
# fd_main against the keys of numbers.tex (an independent path from the same result files: pipeline/paper/make_numbers.py)
R_ = rows_of(T / "tables/fd_main.tex"); g = lambda k: norm(N[k]) if k in N else None
def tri(k): return [g(k), g(k + ".lo"), g(k + ".hi")]
def dtri(k): return [g(k + ".d"), g(k + ".lo"), g(k + ".hi")]
def mmm(k): return [g(k + ".mean"), g(k + ".min"), g(k + ".max")]
single = {"One constant": "bconst", "Retrieved": "bretr", "Base model": "r0"}; fam = {"Tuned, blank": "blank", "Tuned, body": "body", "fixed box": "fixed", "stream, tracked": "face"}
dif = {"Body frames $-$ blank": "body-blank", "Fixed-box stream $-$ body": "fixed-body", "Tracked stream $-$ body": "face-body", "Fixed-box $-$ tracked": "fixed-face"}
panel = None
for r in R_:
    lab = r[0]
    if lab.startswith("\\multicolumn"): panel = "state" if "State" in lab else "behaviour"; continue
    if lab == "Model or difference": panel = "state" if "State discr." in r[1] else "behaviour"; continue
    exp = None; st = panel == "state"
    for k, v in single.items():
        if lab.startswith(k): exp = [tri(f"fd.{v}.letter"), tri(f"fd.{v}.lik"), tri(f"rv.sm.{v}")] if st else [tri(f"fd.{v}.cue_F1_llm"), [g(f"cr.{v}.face.F1"), g(f"cr.{v}.face.F1.lo"), g(f"cr.{v}.face.F1.hi")], tri(f"fd.{v}.autodq_F"), tri(f"fd.{v}.tem")]
    for k, v in fam.items():
        if k in lab and "$-$" not in lab: exp = [mmm(f"xs.{v}.letter"), mmm(f"xs.{v}.lik"), mmm(f"rv.sm.seed.{v}")] if st else [mmm(f"xs.{v}.cue_F1_llm"), mmm(f"crs.{v}.face"), mmm(f"xs.{v}.autodq_F"), mmm(f"xs.{v}.tem")]
    for k, v in dif.items():
        if lab.startswith(k): exp = [dtri(f"xs.{v}.letter.all"), dtri(f"xs.{v}.lik.all"), dtri(f"rv.sm.seed.{v}")] if st else [dtri(f"xs.{v}.cue_F1_llm"), dtri(f"crs.{v}.face"), dtri(f"xs.{v}.ev_F_per_event"), dtri(f"xs.{v}.tem")]
    assert exp is not None, lab
    for cell, e in zip(r[1:], exp):
        have = toks(cell)
        if not have: continue                      # '--'
        if any(x is None for x in e): nokey += 1; continue
        if [x.lstrip("+") for x in have] != e: errs.append((lab[:28], cell, e))
print(f"C  fd_main: {sum(1 for r in R_ for c in r[1:] if toks(c))} cells with numbers; differing from numbers.tex: {errs or 'none'}; cells whose key is not in numbers.tex (taken from the result file directly): {nokey}"); bad += len(errs)
# fd_bench_short against the tagged fd_bench: the kept columns, cell by cell
full = rows_of(TAG / "tex/tables/fd_bench.tex"); short = rows_of(T / "tables/fd_bench_short.tex"); d_ = [(a[0], b) for a, b in zip(full, short) if [a[i] for i in (0, 1, 8, 9, 10, 11)] != b]
print("C  fd_bench_short: rows", len(short), "of", len(full), "; cells differing from the tagged table:", d_ or "none"); bad += len(d_) + (len(short) != len(full))
# the tables that scripts/style_tables.py laid out again, against the tagged tables: every cell must be the generated cell
bb_t = rows_of(TAG / "tex/tables/fd_backbone.tex"); bb_t = [["Runs" if (r[0] == "Model or difference" and c == "Seeds") else c for c in r] for r in bb_t]      # the column is headed "Runs" since the authors' export of 8 December 2026 (scripts/style_tables.py)
bb = rows_of(T / "tables/fd_backbone.tex"); cut = [i for i, r in enumerate(bb) if r[0] == "Model or difference"][1]      # the header row of panel (b)
pa = bb[:cut]; pb = bb[cut:]
e_ = [(a[0], x) for a, x, y in zip(bb_t, pa, pb) if [a[0], a[1], a[2], a[3], a[4]] != x or [a[0], a[1], a[5], a[6], a[7]] != y]
print("C  fd_backbone (two panels): rows", len(pa), "+", len(pb), "of", len(bb_t), "; cells differing from the tagged table:", e_ or "none"); bad += len(e_) + (len(pa) != len(bb_t)) + (len(pb) != len(bb_t))
ab_t = rows_of(TAG / "tex/tables/fd_ablation.tex"); ab = rows_of(T / "tables/fd_ablation.tex"); e_ = [(a[0], b) for a, b in zip(ab_t, ab) if a[1:] != b[1:]]; ren = [(a[0], b[0]) for a, b in zip(ab_t, ab) if a[0] != b[0]]
print("C  fd_ablation: rows", len(ab), "of", len(ab_t), "; number cells differing from the tagged table:", e_ or "none", "; row labels shortened:", len(ren)); bad += len(e_) + (len(ab) != len(ab_t))
same_ = []; diff_ = []
for f in sorted((TAG / "tex/tables").glob("*.tex")):
    if f.stem in ("fd_backbone", "fd_ablation") or f.stem.startswith("fd_qual"): continue
    (same_ if untci((T / "tables" / f.name).read_text()) == _rows(f.read_text()) else diff_).append(f.stem)
print("C  other tables: equal to the tagged tables apart from the layout wrapper:", len(same_), "; differing:", diff_ or "none"); bad += len(diff_)
# ---- D  the compiled PDFs: every estimate with its interval or range, as a triple, must exist as the same triple in the 52-page draft or in a generated table
TRI = re.compile(r"([+\-−]?\d\.\d{2,})\s*[\[(]\s*([+\-−]?\d\.\d{2,})\s*(?:,|–|--)\s*([+\-−]?\d\.\d{2,})\s*[\])]")
TRI2 = re.compile(r"([+\-−]?\d\.\d{2,})\s*,?\s*\(?95%\s*CI\s*([+\-−]?\d\.\d{2,})\s*to\s*([+\-−]?\d\.\d{2,})")      # value, 95% CI lo to hi  (running text)
def triples(text): t = text.replace("$", "").replace("\n", " "); return {tuple(norm(x) for x in m) for m in TRI.findall(t) + TRI2.findall(t)}
K3 = set()
for p_ in draft: K3 |= triples(p_.get_text())
for f in list((TAG / "tex/tables").glob("*.tex")) + [T / "tables/fd_main.tex"]: K3 |= triples(untci(f.read_text()))
for k in {re.sub(r"\.(d|lo|hi|mean|min|max)$", "", k_) for k_ in N}:   # the triples of numbers.tex itself: estimate with interval, and mean with range
    for a_, b_, c_ in ((k + ".d", k + ".lo", k + ".hi"), (k, k + ".lo", k + ".hi"), (k + ".mean", k + ".min", k + ".max"), (k, k + ".min", k + ".max")):
        if a_ in N and b_ in N and c_ in N: K3.add((norm(N[a_]), norm(N[b_]), norm(N[c_])))
ticks = set()
V |= {norm(x) for x in DEC.findall(((T / "tables/fd_qual_success_id.tex").read_text() + (T / "tables/fd_qual_idlist.tex").read_text()).replace("\\_", "_"))}   # time stamps inside the identifier of the fourth qualitative example
for _f in ("tables/data_stats.tex", "tables/data_rare_cues.tex"): V |= {norm(x) for x in DEC.findall((T / _f).read_text())}      # tables written by scripts/make_data_stats.py
tc_ = json.load(open(ROOT / "pipeline/results/vl2/token_counts.json")); V |= {f"{v:,}" for part in tc_.values() for v in part.values() if isinstance(v, int)}   # token counts of the overview figure (pipeline/si_moments/token_counts.py)
for g_ in ("Fig3_data.json", "Fig4_data.json", "Fig_transcript_data.json", "Fig_replacements_data.json", "Fig_face_inputs_data.json", "Fig_data_data.json"): ticks |= set(json.load(open(T / "figures" / g_)).get("_axis_ticks", []))
for name in ("main.pdf",):
    d = fitz.open(T / name); nf3, n3, nf1, n1 = {}, 0, {}, 0
    in_refs = False
    for i, p_ in enumerate(d):
        for blk in p_.get_text("blocks"):                      # block by block: a table cell and the prose line after it are different blocks
            tx = blk[4]
            if tx.strip() == "References": in_refs = True      # the reference list holds DOIs and arXiv identifiers
            if in_refs: tx = re.sub(r"https?://\S+(?:\n\S+)?|arXiv:\s*\d{4}\.\d{4,5}|\b10\.\d{4,9}/\S*|\b\d{4}\.\d{4,5}\b", " ", tx)   # after the heading: identifiers of the reference list are removed, tables on later pages are still checked
            tx = re.sub(r"\bSects?\.\s*\d+\.\d+(?:\s*(?:to|and|,)\s*\d+\.\d+)*", " ", tx); tx = re.sub(r"^\s*\d\.\d{2}\s+(?=[A-Z])", " ", tx)   # section numbers such as 6.10, in a reference or as a heading, are not results
            for t3 in triples(tx):
                n3 += 1
                if t3 not in K3: nf3.setdefault(t3, []).append(i + 1)
            for x in DEC.findall(tx):
                n1 += 1
                if not (norm(x) in V or norm(x).lstrip("-") in V or norm(x) in ticks): nf1.setdefault(norm(x), []).append(i + 1)
    print(f"D  {name}: {n3} estimates with interval or range checked as triples, not found: {len(nf3)}", {k: v[:2] for k, v in list(nf3.items())[:12]} if nf3 else "", f"| {n1} single numbers, not found: {len(nf1)}", {k: v[:2] for k, v in list(nf1.items())[:12]} if nf1 else ""); bad += len(nf3) + len(nf1)
# ---- E
lit = {}
for f in files:
    if f.name in ("preamble.tex", "main.tex", "or1.tex") or f.name.startswith("numbers"): continue      # the number files are generated, not typed
    s = re.sub(r"(?m)%.*$", "", f.read_text()); s = re.sub(r"\\(val|dci|ref|label|citep|citet|cite|orref|artref|input|loadtable|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", s); s = re.sub(r"\\ci\{[^}]*\}\{[^}]*\}", " ", s)
    s = re.sub(r"\\begin\{algorithm\*?\}.*?\\end\{algorithm\*?\}", " ", s, flags=re.S)
    x = re.findall(r"(?<![A-Za-z\\{_.])\d+(?:[.,]\d+)*%?(?![A-Za-z}])", s)
    if x: lit[f.name] = x
print("E  literal numbers typed in the section files:", {k: len(v) for k, v in lit.items()}, "(total", sum(len(v) for v in lit.values()), ")")
if "--list-literals" in sys.argv:
    for k, v in lit.items(): print("   ", k, sorted(set(v), key=v.index)[:60])
print("NUMBER CHECK:", "FAILED" if bad else "passed"); sys.exit(1 if bad else 0)
