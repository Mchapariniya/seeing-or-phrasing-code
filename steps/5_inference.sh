#!/bin/bash
# Step 5: inference on the 782 test moments: answers, letter readout and likelihood readout of every model of the paper, with the replacements of
# the frames at test time (blank frames, another person, the same person at another moment, one repeated frame, random order), the face inputs,
# the runs without transcript and the open models without tuning. Commands of the paper's runs (REGISTRY.csv).
#   bash steps/5_inference.sh [--experiment N] [--run NAME] [--id R...,R...] [--model videollama2|gemma] [--list | --dry-run | --submit | --local] [--short]
#   bash steps/5_inference.sh --text-baselines          the two text-only baselines (constant note, retrieved note)
#   bash steps/5_inference.sh --manifest | --check      number of moments and of rows per output file of every run found, against the author's runs
# Run it in a work root, after step 4 (or with the author's adapters, if you have them). One evaluation of the paper took 0.6 to 1.1 hours for
# VideoLLaMA2 and about 1.25 hours for Gemma 4 31B on one GPU. The inference scripts skip moments that are already in the output files.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -n "${SI_REPO:-}" ] || source "$HERE/env.sh" >/dev/null
export PYTHONNOUSERSITE=1
case "${1:-}" in
  --text-baselines) cd "$SI_ROOT/pipeline/si_moments" && "$PY" make_text_baselines.py;;      # constant note and retrieved note (CPU, minutes; no language model)
  --manifest) "$PY" "$SI_REPO/steps/manifest.py" write 5_inference "$SI_REPO/steps/specs/5_inference.json";;
  --check)    "$PY" "$SI_REPO/steps/manifest.py" write 5_inference "$SI_REPO/steps/specs/5_inference.json" && "$PY" "$SI_REPO/steps/manifest.py" check 5_inference;;
  *)          "$PY" "$SI_REPO/steps/run_registry.py" --kind inference "$@";;
esac
