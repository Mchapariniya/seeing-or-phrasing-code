# Seeds and determinism

Everything a result depends on, with script and line (lines of `pipeline/si_moments/` as shipped, before any change; found by searching every script for `seed`, `default_rng`,
`random_state`, `RandomState` and `random.`). Generation is greedy; no deterministic flag is set; GPU types differed between jobs (`envs/README.md`).

## Decoding and determinism

- **Generation is greedy** everywhere: `do_sample=False` in `eval_vl2.py:111`, `train_vl2.py:110`, `eval_gemma.py:81`, `train_gemma.py:51`, `gen_bench.py:80,96,111,119`, `vl2_core.py:35,39`,
  `run_ming.py:83`, `smoke_ming.py:36`, `omni_core.py:78`, `omni_zeroshot.py:162`, `judge_vl2.py:144`, `parse_cues.py:95`, `parse_gen_cues.py:36`, `llm_coders.py:178`, `gap_closure_vl2.py`.
  Nemotron: `temperature=0.0` through the vLLM server (`gen_bench.py:62`); the engine seed is vLLM's default 0; speculative decoding (3 tokens) and an FP8 key-value cache are on.
  The state-discrimination readouts (letter, likelihood) use logits, no sampling.
- **No deterministic flag is set anywhere**: `torch.backends.cudnn.deterministic`, `torch.use_deterministic_algorithms` and `CUBLAS_WORKSPACE_CONFIG` do not occur. No `random.seed` or
  `np.random.seed` is called except in `fusion_model.py:321` (an early experiment, not on a path of the paper). A replay on another GPU type can differ in single tokens of the generated text.
- Jobs of the same experiment ran on different GPU types (A100, H100, H100 NVL, H200), so equal seeds do not imply bit-identical results even on the author's side.

## Training

| What | Value | Script and line |
|---|---|---|
| Training seed, VideoLLaMA2 (initialisation of the adapter, dropout, order of the training clips) | `--seed`, default **42**; replicates with **43** and **44** and `--split-seed 42` (seeds 43 and 44 are given on the command line, see `jobs/submit_seeds_2026-11-18.sh`, `submit_2026-12-04_letterstart_and_seeds.sh`) | `train_vl2.py:18` (the argument), `:48` `torch.manual_seed(a.seed)`, `:41` and `:118` the order of the clips (`rng.permutation`) |
| Training seed, Gemma 4 | `--seed` default **42**; 43 and 44 with `--split-seed 42` (`jobs/submit_gemma_seeds_2026-11-26.sh`) | `train_gemma.py:18` (default), `:29` `torch.manual_seed`, `:22` and `:58` the order of the moments |
| Inner hold-out split of the training data (the validation people used to pick the epoch) | `default_rng(split_seed if given else seed)`; whole components; `--hold-frac` 0.1 by default in VideoLLaMA2 (`train_vl2.py:21`), 0.2 in Gemma (`train_gemma.py:21`); the replicates keep the split of seed 42 | `train_vl2.py:30-36`; `gemma_core.py:51-59`; recomputed in `pipeline/paper/make_numbers.py:251` |
| A quarter and a half of the training moments (`--train-frac`) | its own generator `default_rng(20261118)`, one permutation of the training clips | `train_vl2.py:40` |
| Subsets for smoke tests (`--limit`) | `random_state = seed` for training; 0 elsewhere (below) | `train_vl2.py:42`, `train_gemma.py:23` |

## Splits, folds and distractors

| What | Value | Script and line |
|---|---|---|
| Split of the moments into components, folds and test (the 20 test components) | the fold assignment is a deterministic greedy balancing without a seed; the split file of the moments uses `default_rng(42)` | `build_folds.py:112`; `build_facedyn_split.py:15` |
| Development and test partition, panels | `--seed` default **42** | `build_partition.py:24,37` |
| Candidate sets of the earlier design | `SEED = 42` | `build_candidate_sets.py:30,47` |
| **Distractor draw** (three distractors per moment; state discrimination) | `build_2afc.py --seed`, default **42** for the main set; the files `cand_2afc_3pis_p100_s43.parquet` and `..._s44.parquet` are further draws (seeds 43, 44) for the robustness check; the order of the options is shuffled with the same generator | `build_2afc.py:34` (argument), `:74` (`default_rng(a.seed)`), `:105` (`rng.shuffle(opts)`) |
| Option order and distractor sets in the k-way runs | `default_rng(zlib.crc32(f"{eid}|{v}|{di}") + seed)`, `--seed` default 7 | `run_omni_kway.py:32,105`; `pilot_mcq.py:45,178` |
| Other person (replacement at test time, frozen models) | `(zlib.crc32(event_id) + seed) % len(others)`, `--seed` default 42 | `run_omni.py:63,94`; `run_ming.py:28,132`; `run_vl.py:21,87` |
| Other person for the tuned models | deterministic: the partner half of the list away, no seed | `eval_vl2.py:48`, `eval_gemma.py:38` |

## Replacements at test time

| What | Value | Script and line |
|---|---|---|
| **Random order of the 16 body frames** | `default_rng(0)`, one `permutation(16)` per moment, moments in sorted order of the identifier | `eval_vl2.py:63`; `eval_gemma.py:49` |
| Random order of events (robustness; the order of the moments in a sequence) | `default_rng(1)` for the order, `default_rng(0)` for the bootstrap | `tem_order.py:26`, `:21` |

## Bootstrap (resampling of components) and sampling in checks

| What | Value | Script and line |
|---|---|---|
| **Cluster bootstrap over components, 2000 draws** | `default_rng(0)`, one generator shared by all tags and all measures of a call | `score_vl2.py:93` |
| other bootstraps, all `default_rng(0)` unless noted | `review_extras.py:32` (0; a second generator `:155` seed 1; a third `:188` seed 2); `tem_order.py:21`; `t3_matched.py:15` (4000 draws); `cue_extras.py:39`; `test_extras.py:34`; `interv_seeds_score.py:21`; `ginterv_score.py:21`; `letter_ans_score.py:25`; `judge_compare.py:29`; `reader_vl2.py:13`; `state_match_nli.py:21`; `oh_cue_agreement.py:31` (2000); `analysis_e1.py:50`; `analysis_t3.py:44`; `analysis_baselines.py:12`; `analysis_additions.py:14` (10000); `analysis_robust.py:12` (10000); `analysis_sensitivity.py:21`; `review2_analyses.py:17` | as listed |
| bootstraps with seed 42 | `analysis_1p3p.py:34` and `analysis_secondary.py:24` (2000 and 5000 draws); `tier_b.py:27`; the pilot analyses `pilot_*_analyze.py` (4000 to 5000 draws) | as listed |
| Subsets of moments for checks | `random_state=0` or `default_rng(0)`: `eval_vl2.py:33`, `eval_gemma.py:28`, `letter_start_gemma.py:20`, `parse_cues.py:68`, `omni_core.py:23`, `run_omni.py:83`, `run_ming.py:46`, `smoke_ming.py:35`, `run_omni_kway.py:39`; judge subset `judge_vl2.py:127`; media checks `check_media.py:44,52`; human sheet `make_human_sheet.py:14` (7); grounding sheets `cue_grounding.py:62,99,105` (0, 1, 2) | as listed |
| Retrieval baselines on frozen features | seeds 0, 1, 2 (`baselines.py:64`, `:374`, `:375`), same-person negatives `default_rng(seed)` `:358` and `default_rng(1234)` `:283` | as listed |
| vLLM server (Nemotron) | engine `seed=0` | server log |

## The intervals of `score_vl2.py` depend on the set and order of the runs

`score_vl2.py` draws the bootstrap once: a single generator `default_rng(0)` (line 93) is used in turn for every tag (run) and every measure of the call. The resampled
component indices therefore depend on **how many runs are scored and in which order** (`--tags a,b,...`). The same run scored alone, or in a different list, gets slightly
different intervals; the point estimates do not change. To reproduce the intervals of the paper, give `score_vl2.py` the same tags in the same order as the author's call
(the registry holds the command of each call). The scripts that use a fresh `default_rng(0)` per call (the others in the table) do not have this dependence on the list.
