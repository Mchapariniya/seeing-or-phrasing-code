#!/usr/bin/env bash
# Step 2: prepare the data: from the downloaded streams (step 1) to the tables and inputs that training and scoring read.
#
#   bash steps/2_prepare_data.sh [--dry-run] [--check] [--only <part>[,<part>...]|cpu|gpu] [--submit] [--force]
#
# Parts, in the order of the chain (GPU = needs a GPU; LONG = hours of CPU; durations are those measured on the author's cluster):
#   moments        moment table (first pass), components and folds, crop tasks                         CPU, minutes (not logged)
#   face_crops     face crops from the native video (20 batches; each native video is downloaded, cut, probed and deleted)
#                                                                                                       CPU LONG: 7 to 14 min per batch on 16 cores, 3.3 node-hours in all
#   streams        stream status and durations                                                           CPU, minutes (not logged)
#   second_pass    moment table (second pass, with the measured durations), folds, crop tasks again, list of windows to retry   CPU, minutes
#   retry_crops    face crops of the windows that changed in the second pass (106 in the author's run)   CPU, minutes
#   window_clips   body window clips (9,822 windows: 9,820 can be made) from the NATIVE video            CPU LONG, see below
#   moment_clips   per-moment clips: solo and side by side (4 shards)                                    CPU: 5 to 6 min per shard
#   core           core moments (4,733 of 4,974)                                                         CPU, minutes (not logged)
#   partition      development fold, panels (read by the face track and the data table)                  CPU, minutes (not logged)
#   distractors    the three distractors per moment with their filters (cosine <= 0.6, entailment <= 0.5; seed 42), and the 1P-IS set that the same
#                  call builds                                                                         GPU: 8 min (A100)
#   cue_parse      cue parse of the behaviour notes with both parsers (Qwen2.5-7B-Instruct, Granite-3.3-8B-Instruct)
#                                                                                                       GPU: 14 to 15 min per shard (H200), second parser 41 min (A100)
#   face_track     16 body frames and 16 face frames per moment, tracked face stream                    CPU: 8 min on 16 cores
#   data_table     data table of the tuned models (instruction, transcript, behaviour and state notes)   CPU: 2 min
#   split          fixed split (test = fold 0; validation = whole components, seed 42), with the check that no component is in two sets   CPU, seconds
#   fixed_face     face frames in the fixed box                                                          CPU: 4 min on 8 workers
#   facexformer    FaceXFormer features                                                                  GPU: 6 min (H100)
#   omnihead       OmniHead features (4 shards, then collect) and the OmniHead label text                GPU: 1.4 to 1.8 h per shard (H100/A100), 4 min to collect (9.7 GPU-hours in all)
#   open_model_inputs  inputs of the open models without tuning (prompt and clip per test moment)        CPU, seconds (not logged)
# `--only cpu` runs all CPU parts, `--only gpu` the four GPU parts (they need the models of step 3 and, for omnihead, the OmniHead environment and
# checkout: run `--only cpu`, then step 3, then `--only gpu`). Without --only everything runs in the order above and stops at the first failure.
# A finished part leaves a marker in pipeline/manifests/.si_done/ and is skipped on the next run (--force runs it again; the scripts themselves also
# skip what they have made). `--submit` sends every command through the scheduler wrappers in jobs/ (sbatch --wait; add your site's options to the
# templates there) instead of running it here.
# WHEN PARTS ARE RUN AGAIN WITH --only, KEEP THE ORDER ABOVE. The core set is read from the moment table of the SECOND pass. A run of `moments`
# (first pass) that is not followed by `second_pass` leaves a table without the measured durations, and `core` then gives another core set (4,679
# in the check run of 9 December 2026; the paper's is 4,733). After a change to the downloads of step 1, run `streams` and `second_pass` again
# before `core` and the parts after it: the stream status records which streams of a recording are present.
# Three scripts refuse to overwrite the table they wrote (distractors, cue_parse, split: these tables are frozen in the paper's project). With
# --force this step moves the old table aside as <name>.before_<date>_<time> before the part runs; it deletes nothing.
#
# THE BODY WINDOW CLIPS (part window_clips) ARE CUT FROM THE NATIVE VIDEO. The paper's clips were not: they were cut from a 720p pack of the videos
# (made by a collaborator in July 2025) that readers do not have. 9,818 of the 9,820 clips of the paper come from that pack; 2 come from the native video
# (cut_upperbody.py without a local copy) because the two windows' recording was not in the pack. This step takes the branch that the pack route did not
# use, for all windows: each native video is downloaded, transcoded to 720p (libx264, preset fast, CRF 23), cut into its windows and deleted. The frames
# that this route gives are NOT ALL IDENTICAL to the paper's, because the 720p version and the clips are encoded again. Measured in the check run of
# 8 and 9 December 2026 on the 16 frames per moment of all 4,730 moments with frames: the FACE frames are identical for every moment; the BODY frames
# are identical for 4,249 moments and differ for 481 (97 of the 782 test moments). Where they differ, the mean absolute difference over the pixels is
# 1.6 of 255 (median over the moments; largest 3.2). Recordings tend to differ or agree as a whole (1,276 recordings agree in all their moments, 292
# differ in all, 74 in some). One model was replayed on the frames of the check run (the first body-frame model of VideoLLaMA2, from the author's
# adapter): identical outputs for the 685 test moments with identical frames, 50 of 97 answers different for the others, all scores within 0.002 of
# the stored ones (README, Sect. 8). The 2 clips that the paper took from the native video were made by an EARLIER version of cut_upperbody.py (scaling the native video to
# height 1280 directly), not by the branch that this step runs. The expected checksums of the frames (expected/2_prepare_data.json, `frames_sample`:
# 50 moments) are those of the paper's frames; in the check run 46 of the 50 were equal for the body and all 50 for the face, so `--check` lists
# that entry as different. The run is long: the CPU parts up to and including the window clips took 13 h 23 min on 16 cores in the check run, and
# every native video is downloaded once.
#
# The commands are those of the job scripts and scheduler records of the author's run wherever they exist (jobs/*.sbatch, jobs/submit_*.sh,
# the scheduler record); where the run was interactive and left no log, the command is the one of the author's notes on the run. Which is which is stated next to every command below ([log] / [notes]).
#
# Ends with a manifest (manifests_out/2_prepare_data.json). `--check` makes the manifest from what is on disk and compares it with
# expected/2_prepare_data.json (the author's run).
#
# STATUS: run on a fresh download in the check of 8 and 9 December 2026, except the part omnihead; see the README, Reproduction status.
set -euo pipefail

STEP=2_prepare_data
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/../env.sh" ]; then
    source "$HERE/../env.sh" "${SI_ROOT:-$(cd "$HERE/.." && pwd)}" >/dev/null   # env.sh takes the work root as its argument; pass it explicitly (else it would read ours)
else   # same defaults as env.sh
    export SI_REPO="${SI_REPO:-$(cd "$HERE/.." && pwd)}"; export SI_ROOT="${SI_ROOT:-$SI_REPO}"; export SI_ENVS="${SI_ENVS:-$SI_ROOT}"
    export HF_HOME="${HF_HOME:-$SI_ROOT/models/hf}"; export PYTHONNOUSERSITE=1
fi
PY="$SI_ENVS/env/bin/python"
export PATH="$SI_ENVS/env/bin:$PATH"
MAN="$SI_ROOT/pipeline/manifests"; RAW="$SI_ROOT/data/raw"; NAT="$SI_ROOT/data/natives_tmp"
ASSETS="${SI_ASSETS:-$SI_ROOT/code/seamless_interaction/assets}"
ACQ="$MAN/acquisition_filelist.csv"
DONE="$MAN/.si_done"
OHPY="$SI_ROOT/omnihead/.pixi/envs/cu124/bin/python"

ALL="moments face_crops streams second_pass retry_crops window_clips moment_clips core partition distractors cue_parse face_track data_table split fixed_face facexformer omnihead open_model_inputs"
GPU="distractors cue_parse facexformer omnihead"
CPU=""; for p in $ALL; do case " $GPU " in *" $p "*) ;; *) CPU="$CPU $p" ;; esac; done

DRY=0; CHECK=0; SUBMIT=0; FORCE=0; ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;; --check) CHECK=1 ;; --submit) SUBMIT=1 ;; --force) FORCE=1 ;;
        --only) shift; ONLY="${1:?--only needs a part, a list of parts, cpu or gpu}" ;;
        -h|--help) sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac; shift
done
case "$ONLY" in cpu) PARTS="$CPU" ;; gpu) PARTS="$GPU" ;; "") PARTS="$ALL" ;; *) PARTS="${ONLY//,/ }" ;; esac
for p in $PARTS; do case " $ALL " in *" $p "*) ;; *) echo "unknown part: $p (parts: $ALL)" >&2; exit 2 ;; esac; done
is_gpu() { case " $GPU " in *" $1 "*) return 0 ;; esac; return 1; }

# ---- how a command is run: here, or through the scheduler wrappers of jobs/ ----
SIDE="$SI_REPO/pipeline/si_moments"
mk() { mkdir -p "$@"; }
sb() { mkdir -p "$SI_ROOT/jobs/logs"; sbatch --wait --chdir="$SI_ROOT" --export=ALL "$@"; }
cpu()  { local t=(); [ "${SI_TIME:-}" ] && t=(--time="$SI_TIME"); if [ $SUBMIT = 1 ]; then sb "${t[@]}" "$SI_REPO/jobs/31_run_py_cpu.sbatch" "$@"; else ( cd "$SIDE" && "$PY" "$@" ); fi; }
gpu()  { local t=(); [ "${SI_TIME:-}" ] && t=(--time="$SI_TIME"); if [ $SUBMIT = 1 ]; then sb "${t[@]}" "$SI_REPO/jobs/30_run_py.sbatch" "$@"; else ( cd "$SIDE" && HF_HOME="$SI_ROOT/models/hf" HF_HUB_OFFLINE=1 "$PY" "$@" ); fi; }
gpu_parse() { local t=(); [ "${SI_TIME:-}" ] && t=(--time="$SI_TIME"); if [ $SUBMIT = 1 ]; then sb "${t[@]}" "$SI_REPO/jobs/20_parse_cues.sbatch" "$@"; else gpu parse_cues.py run "$@"; fi; }
gpu_2afc() { if [ $SUBMIT = 1 ]; then sb "$SI_REPO/jobs/22_build_2afc.sbatch" "$@"; else gpu build_2afc.py "$@"; fi; }
oh()   { local t=(); [ "${SI_TIME:-}" ] && t=(--time="$SI_TIME"); if [ $SUBMIT = 1 ]; then sb "${t[@]}" "$SI_REPO/jobs/35_run_oh.sbatch" "$@"; else
            ( cd "$SIDE" && PYTHONNOUSERSITE=1 PYTHONPATH="$SI_ROOT/omnihead/src:$SI_ENVS/env_oh_extra:$SIDE" TORCH_HOME="$SI_ROOT/models/torch_home" CHECKPOINTS_DIR="$SI_ROOT/omnihead/checkpoints" \
              YOLO_OFFLINE=1 YOLO_CONFIG_DIR="$SI_ROOT/models/torch_home/ultralytics" "$OHPY" "$@" ); fi; }

# ---- the parts. Each command line is printed by `show` in a dry run; [log] = job script or scheduler record of the author's run, [notes] = the author's notes on a run that left no log ----
p_moments() {
    cpu build_moment_table.py --raw "$RAW" --assets "$ASSETS" --acq "$ACQ" --out "$MAN"                                             # [notes]
    cpu build_folds.py --moment-table "$MAN/moment_table.parquet" --acq "$ACQ" --filelist "$ASSETS/filelist.csv" --out "$MAN"     # [notes]
    cpu make_crop_tasks.py --moment-table "$MAN/moment_table.parquet" --acq "$ACQ" --out "$MAN"                                    # [notes]
}
p_face_crops() {   # [log] jobs/03_face_crops.sbatch (array 0-19, 4 at a time); here one batch after the other unless --submit
    mk "$NAT"
    if [ $SUBMIT = 1 ]; then sb "$SI_REPO/jobs/03_face_crops.sbatch"; return; fi
    for b in $(seq 0 19); do
        cpu crop_faces.py --tasks "$MAN/crop_tasks.csv" --batch "$b" --raw "$RAW" --natives "$NAT" --out "$SI_ROOT/data/face_crops" --status-dir "$MAN/crop_status" --workers 5 --dl-workers 8 \
            || echo "batch $b finished with some failures (see $MAN/crop_status); the retry part cuts what is missing"
    done
}
p_streams() {
    cpu make_stream_status.py --raw "$RAW" --acq "$ACQ" --crop-status-dir "$MAN/crop_status" --out "$MAN"                           # [notes]
}
p_second_pass() {   # [notes]; not visible in the scheduler records
    cpu build_moment_table.py --raw "$RAW" --assets "$ASSETS" --acq "$ACQ" --durations "$MAN/durations.csv" --stream-status "$MAN/stream_status.csv" --out "$MAN"
    cpu build_folds.py --moment-table "$MAN/moment_table.parquet" --acq "$ACQ" --filelist "$ASSETS/filelist.csv" --out "$MAN"
    cpu make_crop_tasks.py --moment-table "$MAN/moment_table.parquet" --acq "$ACQ" --out "$MAN"
    cpu make_crop_retry.py                                                                                                            # [notes] writes crop_tasks_retry.csv: 108 windows, the author's list had 106 (+2 of a recording whose video cannot be probed)
}
p_retry_crops() {   # [log] jobs/04_crop_retry_upperbody.sbatch, part 1 (tolerates failures)
    mk "$NAT"
    cpu crop_faces.py --tasks "$MAN/crop_tasks_retry.csv" --batch 0 --raw "$RAW" --natives "$NAT" --out "$SI_ROOT/data/face_crops" --status-dir "$MAN/crop_status_retry" --workers 5 --dl-workers 8 \
        || echo "retry finished with some failures (see $MAN/crop_status_retry)"
}
p_window_clips() {  # [notes] = jobs/04_crop_retry_upperbody.sbatch part 2 WITHOUT --local-root (the author's job used --local-root <pack>)
    mk "$NAT"
    # NOT cheap to repeat: when this part runs again, cut_upperbody.py skips clips that exist, but only after it has downloaded the native video and
    # made its 720p copy again; a second run of the whole part therefore takes as long as the first (about nine hours on 12 workers in the check run).
    # cut_upperbody.py ends with exit code 1 when a window could not be made. In the author's run 2 of the 9,822 windows have no source video
    # (status no_source), so that exit code is expected: the part fails only if a window has another status than ok, cached or no_source.
    SI_TIME="${SI_TIME:-48:00:00}" cpu cut_upperbody.py --tasks "$MAN/crop_tasks.csv" --natives "$NAT" --out "$SI_ROOT/data/upperbody_720p" --status-out "$MAN/upperbody_status.csv" --workers 12 || true
    [ -f "$MAN/upperbody_status.csv" ] || { echo "window_clips: no status file was written" >&2; return 1; }
    awk -F, 'NR>1 {c[$4]++} END {bad=0; for (k in c) {printf "window_clips: %s %d\n", k, c[k]; if (k!="ok" && k!="cached" && k!="no_source") bad=1}; exit bad}' "$MAN/upperbody_status.csv"
}
p_moment_clips() {  # [log] jobs/12_omni_media.sbatch (array 0-3)
    if [ $SUBMIT = 1 ]; then sb "$SI_REPO/jobs/12_omni_media.sbatch"; return; fi
    for i in 0 1 2 3; do
        cpu make_omni_media.py --moment-table "$MAN/moment_table.parquet" --manifests "$MAN" --upperbody "$SI_ROOT/data/upperbody_720p" --raw "$RAW" --acq "$ACQ" \
            --out "$SI_ROOT/data/omni_media" --shard "$i" --n-shards 4 --workers 14
    done
}
p_core()      { cpu audit_manifest.py; }                                                                                                  # [notes]
p_partition() { cpu build_partition.py; }                                                                                                 # [notes]; dev fold 4, seed 42 are its defaults
p_distractors() {   # [log] jobs/22_build_2afc.sbatch; scheduler records show the main set built without arguments (3pis and 1pis together), then 1pis --all-paired
    gpu_2afc                                                                                                                             # [log] as recorded: the call without arguments builds the 3P-IS and the 1P-IS set; the paper uses the 3P-IS set (seed 42, k 3, max-cos 0.6, max-nli 0.5 are the defaults)
}
p_cue_parse() {
    for i in 0 1; do gpu_parse --shard "$i" --n-shards 2; done                                                                           # [log] jobs 8345157/8 used the older positional form "0 2", "1 2" of the same script; options form from [notes]
    cpu parse_cues.py merge                                                                                                              # [notes]
    for i in 0 1; do gpu_parse --model ibm-granite/granite-3.3-8b-instruct --tag granite --shard "$i" --n-shards 2; done                 # [log] jobs 8400769/8400770 (shards written "N" in the record)
    cpu parse_cues.py merge --tag granite                                                                                                # [notes]
}
p_face_track()  { cpu make_face_track.py --events core --workers 16; }                                                                   # [log] job 8429674
p_data_table()  { cpu build_facedyn_data.py; }                                                                                           # [log] job 8429675
p_split()       { cpu build_facedyn_split.py; }                                                                                          # [notes]; refuses to overwrite; asserts that no component is in two sets
p_fixed_face()  { cpu make_fixed_face.py --workers 8; }                                                                                  # [log] job 8513133
p_facexformer() { gpu make_fx_features.py; }                                                                                             # [log] job 8513011
p_omnihead() {      # [log] jobs/submit_omnihead_2026-11-24.sh (shards, collect: --time=04:00:00 and 00:30:00 there); make_oh_text.py [notes]
    for i in 0 1 2 3; do SI_TIME=04:00:00 oh make_oh_features.py --shard "$i" --n-shards 4; done
    SI_TIME=00:30:00 oh make_oh_features.py --collect
    cpu make_oh_text.py
}
p_open_model_inputs() { cpu gen_bench.py --build-inputs; }                                                                               # [notes] "only for the rows that use them"

# ---- state of a part ----
marker() { echo "$DONE/$1"; }
is_done() { [ "$FORCE" = 0 ] && [ -f "$(marker "$1")" ]; }
# tables that the paper's scripts refuse to overwrite once they exist (build_2afc.py, parse_cues.py merge, build_facedyn_split.py)
frozen_of() { case "$1" in distractors) echo "cand_2afc_3pis.parquet cand_2afc_1pis.parquet" ;; cue_parse) echo "cues_3pv.parquet" ;; split) echo "facedyn_split.parquet" ;; esac; }

if [ "$CHECK" = 1 ]; then   # make the manifest from what is on disk and compare it with the author's
    "$PY" "$HERE/manifest.py" write "$STEP" "$HERE/specs/$STEP.json"
    rc=0; "$PY" "$HERE/manifest.py" check "$STEP" || rc=$?
    echo "note: in the author's check run on a fresh download (9 December 2026) 32 entries were equal and these differed:"
    echo "      frames_sample: body frames equal for 46 of the 50 moments, face frames for all 50 (the paper's clips come from the 720p pack, see the header);"
    echo "      files_window_clips, files_clips_solo, files_clips_dyad: the same number of files, total size within 0.1% (encoded again);"
    echo "      files_face_crops: every crop of the author's run, and 118 crops of first-pass windows that the second pass replaced;"
    echo "      textsum_cue_parse_granite: the second parser is a model; 235 of the 4,974 notes were parsed differently (author's run on an A100, check run on an H100);"
    echo "      the three OmniHead entries, because that part was not run. decoder_versions differ if your environment is not the one of step 0."
    exit $rc
fi

if [ "$DRY" = 1 ]; then
    echo "== Step 2 (dry run): data preparation; nothing is run or written =="
    echo "project root: $SI_ROOT   code: $SI_REPO   environment: $PY   mode: $([ $SUBMIT = 1 ] && echo 'scheduler wrappers (jobs/*.sbatch, sbatch --wait)' || echo 'run here')"
    echo "inputs: step 1 (data/raw, acquisition list); models of step 3 for the GPU parts; OmniHead checkout and environment for omnihead"
    echo "output size, measured on the author's run (du): face crops 19.6 GB, window clips 7.3 GB, per-moment clips (solo, dyad) 3.8 GB, data/facedyn 21.2 GB:"
    echo "  about 52 GB, plus the transient native videos (size not recorded) and, for the diagnostic study only, 8.9 GB of further clips (not made here)"
    for p in $PARTS; do
        k=CPU; is_gpu "$p" && k=GPU
        st="would run"; is_done "$p" && st="done (marker): would be skipped"
        echo "-- part $p [$k] $st"
        # the command lines: the part functions with every call printed instead of run
        cpu() { echo "     cd pipeline/si_moments && python $*"; }; gpu() { echo "     [GPU] cd pipeline/si_moments && python $*"; }
        gpu_parse() { echo "     [GPU] python parse_cues.py run $*"; }; gpu_2afc() { echo "     [GPU] python build_2afc.py $*"; }
        oh() { echo "     [GPU, OmniHead environment] python $*"; }; sb() { echo "     sbatch --wait jobs/$(basename "$1") (array)"; }
        mk() { :; }
        ( set +e; "p_$p" ) 2>&1 | sed 's#'"$SI_ROOT"'#<root>#g; s#'"$SI_REPO"'#<repo>#g; s#python \([a-z_0-9]*\.py\)#python \1#' || true
    done
    echo "order: run --only cpu, then step 3 (models), then --only gpu; or everything in one go once the models are there."
    echo "dry run: nothing was run or written."
    exit 0
fi

# ---- run ----
t0=$(date +%s)
mkdir -p "$DONE"
for p in $PARTS; do
    if is_done "$p"; then echo "== part $p: done before, skipped (--force to run again)"; continue; fi
    echo "== part $p: start $(date '+%F %T')"
    if [ "$FORCE" = 1 ]; then       # the scripts of these parts refuse to overwrite their table; a forced run moves the old table aside (nothing is deleted)
        for f in $(frozen_of "$p"); do
            if [ -f "$MAN/$f" ]; then mv "$MAN/$f" "$MAN/$f.before_$(date '+%Y%m%d_%H%M%S')"; echo "   --force: $f of the earlier run moved aside"; fi
        done
    fi
    if [ "$p" = cue_parse ]; then "$PY" "$HERE/restore_note.py"; fi      # the parser's prompt ships without its example from the dataset; see steps/restore_note.py
    "p_$p"
    date '+%F %T' > "$(marker "$p")"
    echo "== part $p: finished"
done

# ---- manifest (only when the whole chain is there) ----
missing=""; for p in $ALL; do [ -f "$(marker "$p")" ] || missing="$missing $p"; done
if [ -z "$missing" ]; then
    "$PY" "$HERE/manifest.py" write "$STEP" "$HERE/specs/$STEP.json"
    echo "step $STEP finished in $(( $(date +%s) - t0 )) s; compare with the author's run: bash steps/$STEP.sh --check"
else
    echo "parts still to run:$missing   (the manifest is written when all parts are done; bash steps/$STEP.sh --check works at any time)"
fi
