#!/usr/bin/env bash
# Step 1: download the part of the Seamless Interaction dataset that the paper uses.
#
#   bash steps/1_download_dataset.sh [--dry-run] [--check] [--only list|main|audio|smplh]
#
# What it fetches: the 1,075 interactions that have at least one recording with third-person annotations, i.e. 2,150 recordings (the
# acquisition list, pipeline/manifests/acquisition_filelist.csv). For every recording the main download takes the observers' notes
# (annotations 3P-IS, 3P-R, 3P-V; 1P-IS and 1P-R where they exist), the voice-activity and word-level transcript streams, and the released
# face boxes and keypoints, the audio and the body-model (SMPL-H) files. Native videos are not downloaded here: step 2
# fetches each one, cuts what it needs and deletes it.
#   --only list    make the acquisition list from the official file list of the dataset's toolbox (and compare it with the shipped list)
#   --only main    the notes, streams and keypoints above (default together with `list`, `audio` and `smplh`)
#   --only audio   the audio files (125 GB; part of the default). REQUIRED by step 2: the side-by-side clip of a moment is cut with the audio of
#                  both recordings, and a moment belongs to the paper's core set only if that clip exists (audit_manifest.py). The tuned
#                  models and the zero-shot open models read no audio; the diagnostic study with frozen Qwen2.5-Omni does.
#   --only smplh   the SMPL-H body-model files (13 GB; part of the default). REQUIRED by step 2 although no experiment reads them: the moment
#                  table records every released stream of a recording, and a moment whose target or partner lacks a stream (audio and
#                  SMPL-H included) is not in the paper's core set (build_moment_table.py, audit_manifest.py)
#
# Tool: pipeline/scripts/download_streams.py, the script that ran (plain HTTP GET against the dataset's public mirror,
# https://dl.fbaipublicfiles.com/seamless_interaction). It is resumable: files that exist and are not empty are skipped. The commands below are
# those of jobs/02_download_streams.sbatch of the author's run; the only change is that the keypoints are fetched without SMPL-H (the author
# fetched "smplh,keypoints" in one call) and that audio and SMPL-H can be fetched as separate sub-steps.
#
# PINS. The public mirror is UNVERSIONED: there is no release tag, commit or checksum list for the files on it. What fixes the part of the
# dataset that is used is (a) the checksums of the toolbox's list files (filelist.csv, interactions.csv, participants.csv, relationships.csv; checked
# below), (b) the acquisition list that is made from them (its rows and their order are compared with the shipped list; the ORDER matters because
# step 2 assigns the folds in that order), and (c) the counts and total sizes per kind of file in expected/1_download_dataset.json. If the mirror
# changes, (c) shows it.
#
# Ends with a manifest (manifests_out/1_download_dataset.json). `--check` makes the manifest from what is on disk and compares it with
# expected/1_download_dataset.json (the author's run).
#
# STATUS: new code, not yet run in full; dry run only. See the README, Reproduction status.
set -euo pipefail

STEP=1_download_dataset
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/../env.sh" ]; then
    source "$HERE/../env.sh" "${SI_ROOT:-$(cd "$HERE/.." && pwd)}" >/dev/null   # env.sh takes the work root as its argument; pass it explicitly (else it would read ours)
else   # same defaults as env.sh
    export SI_REPO="${SI_REPO:-$(cd "$HERE/.." && pwd)}"; export SI_ROOT="${SI_ROOT:-$SI_REPO}"; export SI_ENVS="${SI_ENVS:-$SI_ROOT}"
    export HF_HOME="${HF_HOME:-$SI_ROOT/models/hf}"; export PYTHONNOUSERSITE=1
fi
PY="$SI_ENVS/env/bin/python"
export PATH="$SI_ENVS/env/bin:$PATH"
MAN="$SI_ROOT/pipeline/manifests"
RAW="$SI_ROOT/data/raw"
ASSETS="${SI_ASSETS:-$SI_ROOT/code/seamless_interaction/assets}"
TOOLBOX_URL="https://github.com/facebookresearch/seamless_interaction.git"
TOOLBOX_COMMIT="b61b0324461f05221659cc38a1130f854fdd2855"   # as documented in the author's notes; the checksums below are what is checked

DRY=0; CHECK=0; ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --check) CHECK=1 ;;
        --only) ONLY="${2:?--only needs list, main, audio or smplh}"; shift ;;
        -h|--help) sed -n 2,35p "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
case "$ONLY" in ""|list|main|audio|smplh) ;; *) echo "--only: list, main, audio or smplh" >&2; exit 2 ;; esac
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

# ---- what the parts need: counts and sizes measured on the author's run (pipeline/manifests/download_status.csv, 31,771 files, all ok) ----
# main: annotations 5,971 + metadata 4,300 + keypoints 6,450 = 16,721 files, 31,787,889,144 bytes
# audio: 2,150 files, 124,920,205,340 bytes; SMPL-H: 12,900 files, 12,671,673,873 bytes
plan() {
    local free; free=$(df -Pk "$(d=$SI_ROOT; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; echo "$d")" | awk 'NR==2{printf "%.0f", $4*1024/1e9}')
    echo "== Step 1: download of the dataset subset (2,150 recordings of 1,075 interactions) =="
    echo "download from:  https://dl.fbaipublicfiles.com/seamless_interaction (public mirror, unversioned)"
    echo "into:           $RAW"
    printf '%-8s %9s %12s   %s\n' part files "disk (GB)" "time on the author's cluster (measured) | at 100 Mbit/s | at 1 Gbit/s (estimates)"
    want list  && printf '%-8s %9s %12s   %s\n' list 1 "<0.001" "seconds (official file list from the toolbox repository, a few MB)"
    want main  && printf '%-8s %9s %12s   %s\n' main 16721 "31.79" "about 19 min (190 s measured for 10,271 notes and metadata files, keypoints estimated from the 1,334 s measured for keypoints plus SMPL-H) | about 42 min | about 4 min"
    want audio && printf '%-8s %9s %12s   %s\n' audio 2150 "124.92" "about 4 min (223 s measured) | about 2.8 h | about 17 min"
    want smplh && printf '%-8s %9s %12s   %s\n' smplh 12900 "12.67" "about 6 min (estimated from the measured 1,334 s of SMPL-H plus keypoints) | about 17 min | about 2 min"
    local files=0 gb=0
    want main  && files=$((files+16721)) && gb=$(awk -v a=$gb 'BEGIN{print a+31.79}')
    want audio && files=$((files+2150))  && gb=$(awk -v a=$gb 'BEGIN{print a+124.92}')
    want smplh && files=$((files+12900)) && gb=$(awk -v a=$gb 'BEGIN{print a+12.67}')
    echo "total this run: $files files, $gb GB; free space under $SI_ROOT: $free GB"
    echo "(measured = taken from the scheduler records of the author's run; estimates = bytes divided by the stated rate, no overhead. The author's run took 29 min"
    echo " for all three parts together on the cluster's internal link. Step 2 downloads each native video once (1080x1920 or 2160x3840; the size per video was"
    echo " not recorded) and deletes it after cutting; plan for a few GB of scratch space beyond the figures above.)"
    awk -v need="$gb" -v free="$free" 'BEGIN{ if (free+0 < need*1.05) exit 1 }' || { echo "NOT ENOUGH FREE SPACE for this run (need about $gb GB)"; return 1; }
}

if [ "$CHECK" = 1 ]; then   # make the manifest from what is on disk and compare it with the author's
    specs=("$HERE/specs/$STEP.json")
    compgen -G "$RAW/*/*/audio/*.wav" >/dev/null && specs+=("$HERE/specs/${STEP}_audio.json")
    compgen -G "$RAW/*/*/smplh/*/*.npy" >/dev/null && specs+=("$HERE/specs/${STEP}_smplh.json")
    "$PY" "$HERE/manifest.py" write "$STEP" "${specs[@]}"
    exec "$PY" "$HERE/manifest.py" check "$STEP"
fi

if [ "$DRY" = 1 ]; then
    plan || true
    echo "commands that would run:"
    want list  && echo "  [ -f $ASSETS/filelist.csv ] || git clone $TOOLBOX_URL <code/seamless_interaction>; git checkout $TOOLBOX_COMMIT; sha256sum -c <the four pinned checksums>"
    want list  && echo "  $PY pipeline/scripts/make_acquisition_filelist.py --filelist $ASSETS/filelist.csv --out <temporary file>; compare with $MAN/acquisition_filelist.csv"
    want main  && echo "  $PY pipeline/scripts/download_streams.py --manifest $MAN/acquisition_filelist.csv --out $RAW --groups annotations,metadata --workers 24 --status-out $MAN/download_status.csv"
    want main  && echo "  $PY pipeline/scripts/download_streams.py --manifest $MAN/acquisition_filelist.csv --out $RAW --groups keypoints --workers 16 --status-out $MAN/download_status.csv"
    want audio && echo "  $PY pipeline/scripts/download_streams.py --manifest $MAN/acquisition_filelist.csv --out $RAW --groups audio --workers 16 --status-out $MAN/download_status.csv"
    want smplh && echo "  $PY pipeline/scripts/download_streams.py --manifest $MAN/acquisition_filelist.csv --out $RAW --groups smplh --workers 16 --status-out $MAN/download_status.csv"
    echo "  $PY steps/manifest.py write $STEP steps/specs/$STEP.json   (then: bash steps/$STEP.sh --check)"
    echo "dry run: nothing was fetched or written."
    exit 0
fi

plan
t0=$(date +%s)
mkdir -p "$MAN" "$RAW"

# ---- part list: the acquisition list from the official file list ----
if want list; then
    if [ ! -f "$ASSETS/filelist.csv" ]; then
        mkdir -p "$(dirname "$(dirname "$ASSETS")")"
        git clone "$TOOLBOX_URL" "$(dirname "$ASSETS")" && git -C "$(dirname "$ASSETS")" checkout "$TOOLBOX_COMMIT"
    fi
    ( cd "$ASSETS" && sha256sum -c - <<'EOF'
e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc  filelist.csv
af692f173b346fb3c0985ecce64eb0f6602d7958d3fdd9139bc0a65971485318  interactions.csv
99c418c97e768092e128b96978bf8656b1e599c1c4950cd93b12744d8b11a38d  participants.csv
aa5b272864a55cbddb51da1e5b5467c2f1353fdf897fed78ef7e6684310a6841  relationships.csv
EOF
    )
    tmp="$(mktemp -d)"
    "$PY" "$SI_REPO/pipeline/scripts/make_acquisition_filelist.py" --filelist "$ASSETS/filelist.csv" --out "$tmp/acquisition_filelist.csv"
    ref="$MAN/acquisition_filelist.csv"; [ -f "$ref" ] || ref="$SI_REPO/pipeline/manifests/acquisition_filelist.csv"
    if [ -f "$ref" ]; then
        # same rows, same order, same columns (the shipped file has Windows line endings; the script writes Unix ones, so bytes are not compared)
        "$PY" - "$tmp/acquisition_filelist.csv" "$ref" <<'EOF'
import sys, pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
if not a.equals(b):
    raise SystemExit("the acquisition list made from the official file list DIFFERS from " + sys.argv[2])
print(f"acquisition list: {len(a)} recordings of {a.interaction_key.nunique()} interactions, identical in rows and order to the shipped list")
EOF
    fi
    [ -f "$MAN/acquisition_filelist.csv" ] || cp "$tmp/acquisition_filelist.csv" "$MAN/acquisition_filelist.csv"
    rm -rf "$tmp"
fi

# ---- the downloads: the commands of jobs/02_download_streams.sbatch ----
dl() { "$PY" "$SI_REPO/pipeline/scripts/download_streams.py" --manifest "$MAN/acquisition_filelist.csv" --out "$RAW" --groups "$1" --workers "$2" --status-out "$MAN/download_status.csv"; }
if want main;  then dl annotations,metadata 24; dl keypoints 16; fi
if want audio; then dl audio 16; fi
if want smplh; then dl smplh 16; fi

# ---- manifest ----
specs=("$HERE/specs/$STEP.json")
compgen -G "$RAW/*/*/audio/*.wav" >/dev/null && specs+=("$HERE/specs/${STEP}_audio.json")
compgen -G "$RAW/*/*/smplh/*/*.npy" >/dev/null && specs+=("$HERE/specs/${STEP}_smplh.json")
"$PY" "$HERE/manifest.py" write "$STEP" "${specs[@]}"
echo "step $STEP finished in $(( $(date +%s) - t0 )) s; compare with the author's run: bash steps/$STEP.sh --check"
