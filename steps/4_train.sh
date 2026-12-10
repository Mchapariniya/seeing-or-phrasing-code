#!/bin/bash
# Step 4: training of the tuned models (low-rank adapters on VideoLLaMA2 and on Gemma 4 31B), with the commands of the paper's runs (REGISTRY.csv).
#   bash steps/4_train.sh [--experiment N] [--run NAME] [--id R...,R...] [--model videollama2|gemma] [--list | --dry-run | --submit | --local] [--short]
#   bash steps/4_train.sh --manifest      after the runs have finished: writes the manifest of the adapters found
#   bash steps/4_train.sh --check         compares it with the author's runs (training set sizes and settings must agree; losses are printed side by side)
# Run it in a work root (steps/new_root.sh), after steps 0 to 3. --list (the default) shows the commands and the measured GPU hours and runs nothing.
# One training run of the paper took 1.6 to 2.6 hours on one GPU for VideoLLaMA2 (H100, A100) and 2.6 hours on one H200 for Gemma 4 31B.
# A run that is complete is not repeated by the training scripts unless its folder is removed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -n "${SI_REPO:-}" ] || source "$HERE/env.sh" >/dev/null
export PYTHONNOUSERSITE=1
case "${1:-}" in
  --manifest) "$PY" "$SI_REPO/steps/manifest.py" write 4_train "$SI_REPO/steps/specs/4_train.json";;
  --check)    "$PY" "$SI_REPO/steps/manifest.py" write 4_train "$SI_REPO/steps/specs/4_train.json" && "$PY" "$SI_REPO/steps/manifest.py" check 4_train;;
  *)          "$PY" "$SI_REPO/steps/run_registry.py" --kind training "$@";;
esac
