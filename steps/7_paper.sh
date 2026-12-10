#!/bin/bash
# Step 7: statistics end of the paper: number files, tables and figures, compared with those of the paper as submitted.
#   bash steps/7_paper.sh [--no-pdf] [--check]
# Without a work root (after `source env.sh`) it rebuilds the paper from the author's result files that ship with this folder; this needs no GPU,
# no dataset and a few minutes. In a work root it rebuilds the paper from the results of your own runs.
# What is rebuilt, what is taken from the author's run when the dataset is absent, and the order of the calls: see steps/paper_end.py.
# Needs: Python with the packages of envs/paper_end.txt. The text of the article is not part of this repository; with it in place
# (paper/manuscript/tex/main.tex) the step also compiles the manuscript with tectonic and runs the manuscript check (--no-pdf skips that).
# --check compares the manifest of this run (checksums of every rebuilt file) with expected/7_paper.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -n "${SI_REPO:-}" ] || source "$HERE/env.sh" >/dev/null
export PYTHONNOUSERSITE=1
CHECK=0; ARGS=()
for a in "$@"; do if [ "$a" = "--check" ]; then CHECK=1; else ARGS+=("$a"); fi; done
"$PY" "$SI_REPO/steps/paper_end.py" "${ARGS[@]}"
if [ "$CHECK" = 1 ]; then "$PY" "$SI_REPO/steps/manifest.py" check 7_paper; fi
