#!/bin/bash
# A work root for running the pipeline yourself: a folder with links to the code of this release and with its own, empty data and result folders.
# The author's result files in the release folder are not touched by anything that runs in a work root.
#   bash steps/new_root.sh /path/to/work_root [--share-data /path/to/another/root]
# --share-data links data/ and pipeline/manifests of another root (for example to replay inference on data that are already prepared), and
# with them what steps 3 put there, if present: the model cache models/hf, models/ming_lite_omni, models/torch_home and the third-party code.
# The scheduler wrappers read the models from <work root>/models/hf, so a work root needs this link or its own download (step 3).
# New for the release (not part of the runs of the paper).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:?usage: bash steps/new_root.sh /path/to/work_root [--share-data /path/to/root]}"; SHARE=""
if [ "${2:-}" = "--share-data" ]; then SHARE="${3:?path of the root whose prepared data are shared}"; fi
mkdir -p "$W/pipeline" "$W/models/facedyn" "$W/code" "$W/jobs/logs"
for d in si_moments scripts; do [ -e "$W/pipeline/$d" ] || ln -s "$REPO/pipeline/$d" "$W/pipeline/$d"; done
mkdir -p "$W/pipeline/paper"      # a real folder: the generators write their output below it
for f in "$REPO"/pipeline/paper/*.py "$REPO"/pipeline/paper/as_run; do [ -e "$W/pipeline/paper/$(basename "$f")" ] || ln -s "$f" "$W/pipeline/paper/$(basename "$f")"; done
for f in "$REPO"/jobs/*.sbatch "$REPO"/jobs/*.sh; do [ -e "$f" ] && { [ -e "$W/jobs/$(basename "$f")" ] || ln -s "$f" "$W/jobs/$(basename "$f")"; }; done
for d in steps lists pins envs expected; do [ -e "$W/$d" ] || ln -s "$REPO/$d" "$W/$d"; done
if [ -n "$SHARE" ]; then
  for d in models/hf models/ming_lite_omni models/torch_home; do [ -e "$W/$d" ] || { [ -e "$SHARE/$d" ] && ln -s "$SHARE/$d" "$W/$d"; } || true; done
  if [ -d "$SHARE/code" ] && [ -z "$(ls -A "$W/code" 2>/dev/null)" ]; then rmdir "$W/code" && ln -s "$SHARE/code" "$W/code"; fi
fi
[ -e "$W/models/hf" ] || { [ -d "$REPO/models/hf" ] && ln -s "$REPO/models/hf" "$W/models/hf" || mkdir -p "$W/models/hf"; }
if [ -n "$SHARE" ]; then
  [ -e "$W/data" ] || ln -s "$SHARE/data" "$W/data"
  [ -e "$W/pipeline/manifests" ] || ln -s "$SHARE/pipeline/manifests" "$W/pipeline/manifests"
else
  mkdir -p "$W/data" "$W/pipeline/manifests"
fi
mkdir -p "$W/pipeline/results/vl2"
echo "work root ready: $W"
echo "next:  export SI_ROOT=$W; source $REPO/env.sh"
