#!/bin/bash
# Re-score every FaceDyn result that exists on the test set and rebuild the manuscript. Safe to run at any time: missing results are skipped.
set -euo pipefail
ROOT="${SI_ROOT:?source env.sh first}"; export PYTHONNOUSERSITE=1; PY=$ROOT/env/bin/python; cd $ROOT/pipeline/si_moments
LADDER=r0_rot0_eval,r1_rot0_eval,r1paper_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r2g_rot0_eval,r3g_rot0_eval,r4g_rot0_eval,bench_omni_eval,bench_vl_eval,bench_vl32_eval,bench_vl3_eval,bench_ming_eval,bench_nemo_eval,bench_gemma_eval
EXTRA=g31base_rot0_eval,g31baseblank_rot0_eval,g31blank_rot0_eval,g31body_rot0_eval,g31blank_s43_rot0_eval,g31blank_s44_rot0_eval,g31body_s43_rot0_eval,g31body_s44_rot0_eval,bench_gemma_eval,r0_rot0_eval,r0blank_rot0_eval,r0_noT_rot0_eval,r1blank_noT_rot0_eval,r1g_noT_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r1g_s43_rot0_eval,r3g_rot0_eval,rface_rot0_eval,r3e_projT_rot0_eval,r1blank_s43_rot0_eval,r1blank_s44_rot0_eval,r1g_s44_rot0_eval,r3g_s43_rot0_eval,r3g_s44_rot0_eval,r3g_faceswap_rot0_eval,r3g_faceblank_rot0_eval,r1g_bodyblank_rot0_eval,r1g_bodyswap_rot0_eval,r3g_bodyblank_rot0_eval,r3g_bodyswap_rot0_eval,r1blank_f25_rot0_eval,r1blank_f50_rot0_eval,r1g_f25_rot0_eval,r1g_f50_rot0_eval,r2g_s43_rot0_eval,r2g_s44_rot0_eval,base_retr_eval,base_const_eval,r1g_bodyperson_rot0_eval,r1g_bodystatic_rot0_eval,r1g_bodyshuffle_rot0_eval,r3g_faceperson_rot0_eval,r3g_facestatic_rot0_eval,r1g_liknone_rot0_eval,r1g_likswap_rot0_eval,r5g_rot0_eval,r4g_rot0_eval,r6g_rot0_eval,r6g_ep2_rot0_eval,r1oh_rot0_eval,r1oh_txtswap_rot0_eval
$PY score_vl2.py --tags $LADDER --base r0_rot0_eval,r1_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r3g_rot0_eval --out score_ladder_rot0.json | grep -E "^scored|^written"
$PY score_vl2.py --tags $EXTRA --base g31base_rot0_eval,g31baseblank_rot0_eval,g31blank_rot0_eval,bench_gemma_eval,r6g_rot0_eval,r1oh_rot0_eval,r4g_rot0_eval,r5g_rot0_eval,r0blank_rot0_eval,r1blank_noT_rot0_eval,r1blank_rot0_eval,r1g_rot0_eval,r3g_rot0_eval,r1blank_f25_rot0_eval,r1blank_f50_rot0_eval,r2g_rot0_eval --out score_extra_rot0.json | grep -E "^scored|^written"
$PY review_extras.py | tail -1   # revision analyses on existing outputs (results/vl2/review_rot0.json)
$PY tem_order.py | tail -1       # TEM with the generated events in random order (results/vl2/tem_order_rot0.json)
$PY t3_matched.py | tail -1 || true   # perspective comparison on matched events (results/t3/t3_matched.json; needs the frozen-model outputs)
$PY cue_extras.py | tail -1    # cue F1 by body region; second parser (results/vl2/cue_extras_rot0.json)
$PY test_extras.py | tail -1   # subsets by text sufficiency + frozen models on the test events (results/vl2/extras_rot0.json)
$PY reader_vl2.py --tags $LADDER,$EXTRA --out reader_rot0.json | tail -1
bash $ROOT/pipeline/paper/build.sh
grep -c "Undefined number key" $ROOT/pipeline/paper/ijcv/main.log || true
