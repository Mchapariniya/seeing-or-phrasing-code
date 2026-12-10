#!/bin/bash
# Step 6: scoring. Two parts.
#   bash steps/6_score.sh [--experiment N] [--run NAME] [--id R...,R...] [--list | --dry-run | --submit | --local] [--short]
#       the instruments that need a GPU, with the commands of the paper's runs (REGISTRY.csv): cue parse of the answers (Qwen2.5-7B-Instruct;
#       second parser Granite-3.3-8B-Instruct), text reader, judge for the events and the judge scores (second judge Qwen2.5-32B-Instruct),
#       state match with the entailment model, letter-token diagnostic.
#   bash steps/6_score.sh --stats
#       the statistics on a CPU (cluster bootstrap over components, two thousand draws): the summary files that step 7 reads.
#       The calls are those of the record of the author's scoring (pipeline/paper/as_run/update_results.sh, which ran as a batch job), in its
#       order and with its lists of runs, followed by the analyses that were added in December. The order and the set of the runs matter: the
#       scoring script draws all bootstrap samples from one random generator, so another list gives intervals that differ in the last digit.
#   bash steps/6_score.sh --manifest | --check     row counts of the per-moment files and checksums of the summary files, against the author's
# Run it in a work root, after step 5. Scoring needs the prepared dataset (the observers' notes are the references).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -n "${SI_REPO:-}" ] || source "$HERE/env.sh" >/dev/null
export PYTHONNOUSERSITE=1   # packages of the user's own site directory must not shadow the environment
case "${1:-}" in
  --manifest) "$PY" "$SI_REPO/steps/manifest.py" write 6_score "$SI_REPO/steps/specs/6_score.json";;
  --check)    "$PY" "$SI_REPO/steps/manifest.py" write 6_score "$SI_REPO/steps/specs/6_score.json" && "$PY" "$SI_REPO/steps/manifest.py" check 6_score;;
  --stats)
    REC="$SI_REPO/pipeline/paper/as_run/update_results.sh"
    cd "$SI_ROOT/pipeline/si_moments"
    eval "$(grep -E '^(LADDER|EXTRA)=' "$REC")"                       # the two lists of runs, as recorded
    # the recorded calls, one by one (not the call for an analysis of an earlier design, and not the build of the old manuscript)
    # Two of the recorded calls (test_extras.py, reader_vl2.py) also read the answers of a frozen text reader on the reference texts
    # (pipeline/results/baselines_cheap), which come from the study that preceded the paper and are not made by any step here. No value of the
    # paper depends on the two files they write (extras_rot0.json, reader_rot0.json). Without those inputs the two calls are skipped and named.
    FAIL=""; SKIP=""
    have_reader() { ls "$SI_ROOT"/pipeline/results/baselines_cheap/llm_3pis_shard*.csv >/dev/null 2>&1; }
    run() { echo "+ $*"; "$@" || FAIL="$FAIL
  $*"; }
    while IFS= read -r line; do cmd="${line%%|*}"
      case "$cmd" in *test_extras.py*|*reader_vl2.py*) have_reader || { SKIP="$SKIP
  $cmd"; continue; } ;; esac
      echo "+ $cmd"; eval "$cmd" || FAIL="$FAIL
  $cmd"
    done < <(grep -E '^\$PY ' "$REC" | grep -v 't3_matched')
    # analyses added in December 2026 (run by hand; confirmed by a re-run, see REGISTRY.csv)
    G=g31body_rot0_eval,g31blank_rot0_eval,g31body_bodyblank_rot0_eval,g31body_bodyswap_rot0_eval,g31body_bodyperson_rot0_eval,g31body_bodystatic_rot0_eval,g31body_bodyshuffle_rot0_eval
    run "$PY" score_vl2.py --tags $G --base g31body_rot0_eval,g31blank_rot0_eval --out score_ginterv_rot0.json
    run "$PY" ginterv_score.py
    run "$PY" interv_seeds_score.py
    run "$PY" letter_ans_score.py
    run "$PY" review2_analyses.py
    run "$PY" oh_cue_agreement.py
    # the diagnostic study with frozen Qwen2.5-Omni (only if its inference was run: pipeline/results/omni/e1_test)
    if [ -d "$SI_ROOT/pipeline/results/omni/e1_test" ]; then
      run "$PY" analysis_e1.py --tag e1_test --subset test --boot 10000 --perm 10000
      run "$PY" analysis_e1.py --tag e1_test --subset panel500 --boot 10000 --perm 10000
    fi
    [ -z "$SKIP" ] || echo "skipped (inputs of the earlier study absent; no value of the paper depends on them):$SKIP"
    if [ -n "$FAIL" ]; then echo "FAILED calls:$FAIL" >&2; exit 1; fi
    ;;
  *)          "$PY" "$SI_REPO/steps/run_registry.py" --kind scoring "$@";;
esac
