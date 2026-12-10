#!/usr/bin/env python3
"""Step 7: statistics end of the paper. Rebuilds the number files, the tables and the figures from the result files into a fresh folder
(paper/rebuild below the project root) with the scripts that built the paper, and compares every rebuilt file with the file of the paper as
submitted (paper/manuscript/tex) and the values that the paper uses with expected/paper_values.json.

The text of the article (section files, title page, bibliography) is not part of this repository, so no manuscript is compiled here. If the
text is present (paper/manuscript/tex/main.tex), the step also compiles it and runs the manuscript check, as in the author's project.

  python steps/paper_end.py [--no-pdf] [--keep]

Two levels, chosen by what is present:
  with the prepared dataset (pipeline/manifests/facedyn_data.parquet exists): everything is rebuilt, also the dataset statistics, the summaries
      over seeds, the qualitative tables and the frame strips;
  without it: everything that needs no dataset content is rebuilt from the shipped result files. Taken from the author's run instead:
      the 31 values of pipeline/manifests/paper_aggregates.json (dataset statistics; read by make_numbers.py), numbers_extra.tex and
      numbers_qual.tex (17 values that are computed from per-moment files together with the observers' notes), the statistics of cues and notes
      (numbers_data.tex, the two tables data_stats.tex and data_rare_cues.tex and the figure Fig_data, all made by make_data_stats.py from the
      observers' notes and their cue parses), and the seed means inside Fig3_data.json. The qualitative tables and all pictures of recordings are replaced by placeholders, because they show dataset content.

The order of the calls is the order in which the paper was built; no script is changed by this step. This file is new (a thin driver)."""
from __future__ import annotations
import filecmp, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("SI_ROOT") or REPO)
M = REPO / "paper/manuscript"          # sources as submitted
B = ROOT / "paper/rebuild"             # rebuilt here (two levels below the project root, as the scripts expect)
G = ROOT / "pipeline/paper/ijcv"       # where make_numbers.py and make_tables.py write
PY = os.environ.get("PY") or sys.executable
HAVE_DATA = (ROOT / "pipeline/manifests/facedyn_data.parquet").exists()
HAVE_TEXT = (M / "tex/main.tex").exists()      # the text of the article: not shipped with the repository
HAND = ["main.tex", "preamble.tex", "ijcvtheme.tex", "front.tex", "declarations.tex", "app_tables.tex", "refs.bib", "sn-jnl.cls", "sn-apacite.bst", "tables/design.tex", "figures/overview.tex"]
FROM_TABLES = ["fd_bench.tex", "fd_backbone.tex", "fd_ablation.tex", "fd_regions.tex", "app_prompts.tex"]                       # outputs of make_tables.py that the later scripts read
FROM_TABLES_DATA = ["fd_qual.tex", "fd_qual_idlist.tex", "fd_qual_ids.json"]  # qualitative tables: only with the dataset
NOTE = "(shown after data preparation: this text is dataset content)"


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    e = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT / "pipeline/si_moments") + os.pathsep + os.environ.get("PYTHONPATH", ""), MPLBACKEND="Agg")
    e.update(env or {})
    r = subprocess.run(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit(f"FAILED: {' '.join(str(c) for c in cmd)}")


def placeholders() -> None:
    """stand-ins for the files that show dataset content, with the geometry and the row labels that the later scripts expect"""
    from PIL import Image
    for n in ("qual_1.jpg", "qual_2.jpg", "qual_3.jpg", "qual_s1.jpg"):
        Image.new("RGB", (3248, 569), (225, 225, 225)).save(B / "tex/figures" / n, quality=88)
    rows = "\\qobs{Observer (reference)} & \\qpart{B} " + NOTE + " \\qpart{S} " + NOTE + " \\\\\n\\qsys{VideoLLaMA2, tuned, body frames} & \\qpart{B} " + NOTE + " \\qpart{S} " + NOTE + " \\\\\n"
    tab = "% PLACEHOLDER written by steps/paper_end.py: the table holds observers' notes and is rebuilt after data preparation\n\\begin{tabular}{lp{12cm}}\n" + rows + "\\end{tabular}\n"
    for n in ("fd_qual_main.tex", "fd_qual_rest.tex", "fd_qual2a.tex", "fd_qual2b.tex", "fd_qual_success.tex"):
        (B / "tex/tables" / n).write_text(tab)
    for n in ("fd_qual_idlist.tex", "fd_qual_success_id.tex"):      # identifiers of moments: no dataset content, taken from the sources as submitted
        shutil.copy(M / "tex/tables" / n, B / "tex/tables" / n)


def main() -> int:
    no_pdf = "--no-pdf" in sys.argv
    print(f"step 7, level: {'with the prepared dataset' if HAVE_DATA else 'from the shipped result files (no dataset)'}", flush=True)
    # ---- 1. the two generators of the pipeline
    run([PY, "pipeline/paper/make_numbers.py"], ROOT)
    run([PY, "pipeline/paper/make_tables.py"], ROOT)
    if HAVE_DATA:
        run([PY, "-c", "import make_figures_fd as m; m.qual()"], ROOT / "pipeline/paper")
    # ---- 2. a fresh folder with the hand-written sources and the scripts
    if B.exists():
        shutil.rmtree(B)
    for d in ("tex/tables", "tex/figures", "generated/tex/tables", "plan"):
        (B / d).mkdir(parents=True)
    shutil.copytree(M / "scripts", B / "scripts")
    for f in (HAND + [p.name for p in (M / "tex").glob("sec_*.tex")]) if HAVE_TEXT else []:
        shutil.copy(M / "tex" / f, B / "tex" / f)
    shutil.copy(M / "plan/result_files.sha256", B / "plan/result_files.sha256")
    shutil.copy(G / "numbers.tex", B / "generated/tex/numbers.tex")
    shutil.copy(G / "numbers.tex", B / "tex/numbers.tex")
    for p in (G / "tables").glob("*.tex"):
        shutil.copy(p, B / "generated/tex/tables" / p.name)
    for p in (G / "tables").glob("*"):      # the paper's folder of tables held every output of make_tables.py; the later scripts take what they need
        if HAVE_DATA or p.name not in FROM_TABLES_DATA:
            shutil.copy(p, B / "tex/tables" / p.name)
    assert all((B / "tex/tables" / n).exists() for n in FROM_TABLES), "make_tables.py did not write the tables that the later scripts read"
    # the prompt table is made from the generated prompt listing; one cross-reference in it was adapted to the single article
    s = (G / "tables/app_prompts.tex").read_text()
    a = "Sect.~\\ref{sec:exp-results}; their identifiers"
    assert s.count(a) == 1
    (B / "tex/tables/app_prompts_or.tex").write_text(s.replace(a, "Sect.~\\artref{sec:exp-results} of the article; their identifiers"))
    if HAVE_DATA:
        for i in (1, 2, 3):
            shutil.copy(G / "figures" / f"qual_{i}.jpg", B / "tex/figures" / f"qual_{i}.jpg")
        for n in ("fd_qual2a.tex", "fd_qual2b.tex"):      # two tables of an earlier supplement that style_tables.py still opens; they are not in the paper
            (B / "tex/tables" / n).write_text("% stand-in written by steps/paper_end.py: this table is not part of the paper\n")
    else:
        placeholders()
        for n in ("numbers_extra.tex", "numbers_qual.tex", "numbers_data.tex", "tables/data_stats.tex", "tables/data_rare_cues.tex", "figures/Fig_data.pdf", "figures/Fig_data_data.json"):
            shutil.copy(M / "tex" / n, B / "tex" / n)
        shutil.copy(M / "tex/figures/Fig3_data.json", B / "tex/figures/Fig3_data.json")
    # ---- 3. the scripts of the manuscript, in the order in which the paper was built
    S = B / "scripts"
    if HAVE_DATA:
        run([PY, "scripts/extra_summaries.py"], B)
    for s_ in ("make_seed_numbers", "make_ablation_tables", "make_contrast_table"):
        run([PY, f"scripts/{s_}.py"], B)
    if HAVE_DATA:
        run([PY, "scripts/make_data_stats.py"], B)      # statistics of cues and notes (after the seed numbers, which it checks itself against)
    run([PY, "scripts/make_sub_tables.py"] if HAVE_DATA else [PY, "-c", "import make_sub_tables as m; m.fd_main(); m.bench_short()"], B if HAVE_DATA else S)
    run([PY, "scripts/style_tables.py"], B)
    run([PY, "scripts/make_prompt_table.py"], B)
    if HAVE_DATA:
        run([PY, "scripts/make_qual_success.py"], B)
        run([PY, "make_figures.py"], S)
    else:
        run([PY, "-c", "import make_figures as m; m.fig1_assets(); m.fig3(); m.fig4(); m.fig_transcript(); m.fig_replace(); m.fig_face()"], S, {"FIG_REUSE": "1"})
    # ---- 4. comparison with the sources as submitted
    skip = {"figures/Fig1_body.jpg", "figures/Fig1_body_s.jpg", "figures/Fig1_face_s.jpg", "figures/Fig1_head_s.jpg", "figures/overview_example.tex", "figures/qual_1.jpg", "figures/qual_2.jpg",
            "figures/qual_3.jpg", "figures/qual_s1.jpg", "tables/fd_qual_main.tex", "tables/fd_qual_rest.tex", "tables/fd_qual_success.tex", "tables/fd_qual2a.tex", "tables/fd_qual2b.tex", "tables/fd_qual.tex"}
    same, diff, only = [], [], []
    for p in sorted(x for x in (B / "tex").rglob("*") if x.is_file()):
        rel = str(p.relative_to(B / "tex"))
        if rel in skip or p.suffix in (".pdf", ".png"):
            continue                     # dataset content (not shipped), and drawings (their plotted values are compared through the *_data.json files)
        o = M / "tex" / rel
        if rel == "numbers.tex":
            # the generator of this release writes the values that the paper needs; the file as submitted also holds values of earlier drafts.
            # Compared value by value: every key written here must have the value of the submitted file.
            rd = lambda q: dict(re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", q.read_text()))
            new, old = rd(p), rd(o)
            off = [k for k in new if old.get(k) != new[k]]
            print(f"numbers.tex: {len(new)} keys written, {len(new) - len(off)} with the value of the submitted file, {len(off)} different {off[:8] if off else ''} (the submitted file holds {len(old)} keys)")
            (diff if off else same).append(rel)
            continue
        if not o.exists():
            only.append(rel)
        elif filecmp.cmp(p, o, shallow=False):
            same.append(rel)
        else:
            diff.append(rel)
    print(f"rebuilt files identical to the files of the paper as submitted: {len(same)}; different: {diff or 'none'}; rebuilt but not among the submitted files: {only or 'none'}")
    # the keys that the paper uses, value by value
    num = {}
    for f in ("numbers.tex", "numbers_extra.tex", "numbers_seeds.tex", "numbers_review2.tex", "numbers_ginterv.tex", "numbers_qual.tex", "numbers_data.tex"):
        for k, v in re.findall(r"(?m)^\\@namedef\{num@([^}]+)\}\{(.*)\}$", (B / "tex" / f).read_text()):
            num.setdefault(k, v)
    exp = json.load(open(REPO / "expected/paper_values.json"))
    wrong = {k: (num.get(k), v) for k, v in exp["keys"].items() if num.get(k) != v}
    print(f"keys used by the paper: {len(exp['keys'])}; with another value than in the paper: {len(wrong)}", dict(list(wrong.items())[:10]) if wrong else "")
    bad = len(diff) + len(wrong)
    # ---- 5. manifest of this run
    man = {"level": "with the prepared dataset" if HAVE_DATA else "from the shipped result files",
           "files": {rel: hashlib.sha256((B / "tex" / rel).read_bytes()).hexdigest() for rel in same + diff + only}, "keys_used": len(exp["keys"]), "keys_wrong": len(wrong), "files_different": diff}
    (ROOT / "manifests_out").mkdir(exist_ok=True)
    (ROOT / "manifests_out/7_paper.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    # ---- 6. the manuscript and the manuscript check
    if not HAVE_TEXT:
        print("The text of the article is not part of this repository: no manuscript is compiled. The comparisons above are the result of this step.")
    elif not no_pdf:
        tect = shutil.which("tectonic") or str(Path(os.environ.get("SI_ENVS", ROOT)) / "env_tex/bin/tectonic")
        if not Path(tect).exists():
            print("tectonic not found: the manuscript was NOT compiled and the manuscript check did NOT run. Get tectonic with\n"
                  "  bash steps/0_environments.sh --only env_tex\nor run this step with --no-pdf. The comparisons above are complete.")
            print("STEP 7:", "FAILED" if bad else "comparisons passed; manuscript check not run (exit code 2)")
            return 1 if bad else 2
        else:
            for _ in (1, 2):
                r = subprocess.run([tect, "-X", "compile", "main.tex", "--keep-intermediates", "--keep-logs"], cwd=B / "tex", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:])
                raise SystemExit("FAILED: the manuscript did not compile")
            r = subprocess.run([PY, "scripts/check_numbers.py"], cwd=B, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))
            print(r.stdout[-2500:])
            print(f"rebuilt manuscript: {B / 'tex' / 'main.pdf'}" + ("" if HAVE_DATA else " (placeholders stand in for the qualitative figures and tables, so it is shorter than the paper)"))
            bad += r.returncode != 0
    print("STEP 7:", "FAILED" if bad else "passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
