# Environments

The paper's results were made in **four conda environments, one pixi environment, three overlay folders and a LaTeX environment**. They were never merged: the models
need incompatible versions of `torch` and `transformers`. This folder holds one lock file per environment, as the environment was installed when the results were
made (package lists read from the installed environments on 8 December 2026). `steps/0_environments.sh` builds them (`--only <part>` for one of them,
`--dry-run` to see the plan and the disk space, `--check` to compare the result with `expected/0_environments.json`).

| File | Environment | Python | torch | transformers |
|---|---|---|---|---|
| `env.conda.txt` (exact conda packages), `env.pip.txt` (pip packages on top) | `env` (shared) | 3.12.16 | 2.6.0+cu124 | 5.22.1 |
| `env_vl2.conda.txt` (exact conda packages), `env_vl2.pip.txt` (pip packages on top) | `env_vl2` | 3.10.22 | 2.2.0+cu121 | 4.40.0 |
| `env_ming.conda.txt` (exact conda packages), `env_ming.pip.txt` (pip packages on top) | `env_ming` | 3.10.22 | 2.1.2+cu121 | 4.45.0 |
| `env_vl3_extra.lock.txt` | overlay of `env_ming` (4 packages) | 3.10 | (from `env_ming`) | (from `env_ming`) |
| `env_vllm.conda.txt` (exact conda packages), `env_vllm.pip.txt` (pip packages on top) | `env_vllm` | 3.12.16 | 2.13.0 (CUDA 13.0) | 5.19.0 (vllm 0.32.0) |
| `env_vllm_extra.lock.txt` | overlay of `env_vllm` (peft, accelerate) | 3.12 | (from `env_vllm`) | (from `env_vllm`) |
| `omnihead_pixi_cu124.lock.txt` (the packages of the author's environment, as a list; OmniHead's own project and lock files are not part of this release) | OmniHead pixi environment `cu124` | 3.10.14 | 2.5.1 (conda, CUDA 12.4) | not installed |
| `env_oh_extra.lock.txt` | overlay of the OmniHead environment (pandas, pyarrow) | 3.10 | - | - |
| `env_tex.lock.txt` | `env_tex` (tectonic 0.17.0, no Python) | - | - | - |
| `pymupdf.lock.txt` | vendored PyMuPDF 2.2 for the manuscript check | 3.11 or later | - | - |
| `paper_end.txt` | the packages of the last step on a laptop (versions of `env`) | 3.12 | none | none |

Each conda environment is recorded in two files: the conda part as `conda list --explicit` (exact packages with their builds) and the pip part as the list of packages
that pip installed on top. Numbers of packages (conda / pip): `env` 288 / 105, `env_vl2` 149 / 71, `env_ming` 149 / 97 (of which openai-whisper is built from source and
flash-attn comes from a release wheel), `env_vllm` 25 / 202; overlays `env_vllm_extra` 2, `env_vl3_extra` 4, `env_oh_extra` 6; OmniHead pixi (pip view) 94; `env_tex` 1; `pymupdf` 1.
A plain `pip freeze` of these environments is NOT installable: it also lists the conda packages, and on the author's cluster one package of a system module.

## Which environment runs what

| Model family or step | Scripts | Environment (Python, torch, transformers) |
|---|---|---|
| VideoLLaMA2-7B-16F: tuning, evaluation, replacements at test time, face inputs (FaceXFormer tokens, OmniHead tokens and labels) | `train_vl2.py`, `eval_vl2.py`, `eval_selected.py`, `run_vl2_zeroshot.py`, `vl2_core.py`, `fx_core.py` | `env_vl2` (3.10.22, 2.2.0+cu121, 4.40.0). The VideoLLaMA2 source is put on `sys.path` by `vl2_core.py`, not installed |
| Gemma 4 31B, tuned and evaluated; letter readout | `train_gemma.py`, `eval_gemma.py`, `gemma_core.py`, `letter_*_gemma.py` | `env_vllm` + overlay `env_vllm_extra` on `PYTHONPATH` (3.12.16, 2.13.0, 5.19.0; peft 0.22.0) |
| Gemma 4 31B without tuning | `gen_bench.py --model gemma`, `token_counts.py` | `env_vllm` |
| Nemotron 3.5 Super VL (NVFP4) | `vllm serve` and the client `gen_bench.py --model nemo` | `env_vllm` (vllm 0.32.0; engine seed 0, speculative decoding, FP8 key-value cache) |
| Qwen2.5-Omni-7B | `run_omni.py`, `omni_zeroshot.py`, `omni_core.py`, `run_omni_kway.py`, `gen_bench.py --model omni` | `env` (3.12.16, 2.6.0+cu124, 5.22.1) |
| Qwen2.5-VL-7B and 32B | `run_vl.py`, `gen_bench.py --model vl / vl32` | `env` |
| VideoLLaMA3-7B | `gen_bench.py --model vl3` | `env_ming` + overlay `env_vl3_extra` on `PYTHONPATH` (3.10.22, 2.1.2+cu121, 4.45.0) |
| Ming-Lite-Omni | `run_ming.py`, `smoke_ming.py`, `gen_bench.py --model ming` | `env_ming` |
| OmniHead (tokens and labels for the face-input experiment) | `make_oh_features.py` | OmniHead pixi environment + overlay `env_oh_extra` (3.10.14, 2.5.1, no transformers) |
| FaceXFormer tokens (face-input experiment) | `make_fx_features.py`; `fx_core.py` inside training and evaluation | training and evaluation in `env_vl2`; **the environment of `make_fx_features.py` is not recorded** (it imports torch and torchvision only) |
| Instruments: parser, judge, text reader (Qwen2.5-7B-Instruct), second judge (Qwen2.5-32B-Instruct), second parser (Granite-3.3-8B-Instruct) | `parse_cues.py`, `parse_gen_cues.py`, `judge_vl2.py`, `gap_closure_vl2.py`, `reader_vl2.py`, `text_llm_zeroshot.py` | `env` |
| Instruments: sentence embeddings (all-mpnet-base-v2), entailment (deberta-large-mnli) | `build_2afc.py`, `state_match_nli.py`, `analysis_t3.py`, `review_extras.py`, ... | `env` (sentence-transformers 6.2.0) |
| Data preparation (crops, upper-body clips, media, features) | `crop_faces.py`, `cut_upperbody.py`, `make_omni_media.py`, `make_face_track.py`, `build_facedyn_data.py` | `env` (conda ffmpeg 9.0.2) |
| Scoring, bootstrap, statistics | `score_vl2.py` and the other scoring scripts | `env` (CPU) |
| Numbers, tables, figures | `make_numbers.py`, `make_tables.py`, `make_figures_fd.py`, manuscript scripts | `env`; on a laptop the subset in `paper_end.txt` |
| Manuscript check | `check_numbers.py` | `env` plus the vendored PyMuPDF (`pymupdf.lock.txt`) |
| PDF | `build.sh` | `env_tex` (tectonic 0.17.0) |

The mapping for scripts without an explicit job-script line (for example the `analysis_*.py` family) was derived from their imports and from `update_results.sh`.

## Hardware of the runs

The job logs (786 log files, 249 `nvidia-smi` lines) show four GPU types: **A100-SXM4-80GB**, **H100 80GB HBM3**, **H100 NVL** (95,830 MiB) and **H200** (143,771 MiB).
Only Gemma 4 and Nemotron were pinned to a type (`--gres=gpu:H200:1`; all `sm_g31*` and `sm_nemo*` jobs ran on H200). VideoLLaMA2, Ming, Qwen2.5-Omni and the seeds ran on
whichever of the four was free: **the same experiment can have jobs on different GPU types** (for example 17 evaluation jobs on A100, 14 on H100 NVL, 11 on H100, 4 on H200).
Greedy decoding in bfloat16 is not guaranteed to give bit-identical text on different GPU types. The GPU type of a job is in its log, not in the result files.

Memory needs, from the job scripts and the run notes:

| Run | GPU memory | Host memory, time (job script) | Source |
|---|---|---|---|
| VideoLLaMA2-7B tuning, body frames | peak 68.7 GB (smoke) and 70.7 GB (full run) at batch size 2: **an 80 GB GPU** | 64 GB, 12 h | run notes of 2026-11-16/17 |
| VideoLLaMA2-7B tuning with a second video stream (face frames) | peak 81.0 GB at batch size 2, so these runs used batch size 1 with 32 accumulation steps (same effective batch) | 64 GB, 12 h | run notes of 2026-11-17 |
| VideoLLaMA2-7B evaluation, zero-shot | not recorded in the notes; the evaluation jobs ran on the same four GPU types | 64 GB, 12 h | `jobs/33_run_vl2.sbatch` |
| Qwen2.5-Omni-7B | peak 19.6 GB (smoke), 21 GB (full) | 64 GB, 12 h | run notes of 2026-11-13/14 |
| Ming-Lite-Omni | peak 47.5 GB; the job refuses GPUs below 60 GB | 96 GB, 12 h | `jobs/29_run_ming.sbatch`, `34_run_ming_py.sbatch` |
| OmniHead features | not recorded | 48 GB, 6 h | `jobs/35_run_oh.sbatch` |
| Gemma 4 31B tuning | peak 115.5 GB (smoke) and 118.8 GB (full) of 141 GB; weights 62 GB in bfloat16 | 120 GB, 12 h | `jobs/38_run_gemma_tune.sbatch`; run notes of 2026-11-25 |
| Gemma 4 31B evaluation | peak 67 GB (smoke) | 120 GB | run notes of 2026-11-25 |
| Nemotron 3.5 Super VL NVFP4 | one H200, `--gpu-memory-utilization 0.89`; weights 75 GB | 160 GB, 6 h | `jobs/36_run_nemotron.sbatch` |
| Qwen2.5-VL-32B, second judge Qwen2.5-32B-Instruct | weights 65 to 68 GB in bfloat16; peak not recorded here | 64 GB | `jobs/30_run_py.sbatch` |

## What could not be determined

| Environment | Not determined |
|---|---|
| all | NVIDIA driver version of the nodes (the logs call `nvidia-smi` with the name and memory only) and any system CUDA toolkit (none was loaded; the CUDA runtime comes from the wheels) |
| `env` | It was cloned from another environment of the author (conda history: the clone only) and extended by many pip installs that are not logged; the lock file is the only record. The versions in the list are those of the installed packages; whether every one of them is still on PyPI under that version was not checked (no network use). 36 of its packages were installed from conda-forge builds or local archives |
| `env_vl2` | The unpinned names in `jobs/32_build_env_vl2.sbatch` (pandas, pyarrow, scipy, pydantic, pillow) resolved to the versions in the list; a rebuild from the job script alone would resolve to other ones |
| `env_ming` | The unpinned names in `jobs/27_build_env_ming.sbatch` (accelerate, pandas, pyarrow, scipy, librosa, timm) likewise. The PYTHONPATH that put `env_vl3_extra` in front of it for VideoLLaMA3 was set by the submitting shell, in no job script. flash-attn is built for CUDA 12.2 / torch 2.1 and was installed from a release wheel next to a CUDA 12.1 torch |
| `env_vllm` | The pip installs after creation are not logged (vllm and what it brings). The build of the folder `cuda_link` and the job's CUDA variables are known (`jobs/36_run_nemotron.sbatch`); the vLLM logs warn that the CUDA toolkit headers are incompatible (8 logs). A folder `env_vllm/external/ffmpeg` (FFmpeg 8.1.1 headers, VP9 decoder only) exists whose use is unknown; it is not reproduced |
| `env_vllm_extra`, `env_vl3_extra`, `env_oh_extra` | The pip call that made each folder is not logged (`--no-deps --target` is stated for the first two in job scripts and notes) |
| OmniHead pixi | The environment was made from `pixi.toml` and `pixi.lock` of the author's checkout of OmniHead, a version that had not been published; those files are OmniHead's and are not shipped (`pins/omnihead.md`). Step 0 lets pixi resolve the environment from the project file of whatever OmniHead checkout is present. The editable install of OmniHead pointed to a path of another machine and was overridden by `PYTHONPATH`. A second pixi environment `default` exists and was used by no job. The weights are those of the public hub repositories, by checksum (`pins/third_party.md`) |
| `env_tex` | The tectonic bundle that it downloaded on first use (not recorded) |
| vendored PyMuPDF | No log of its installation; the folder holds pymupdf 2.2 without its dependencies; which Python ran the check with it is not recorded |
| `make_fx_features.py` | The environment of the extraction job `sm_fx_8513011` (see the table above) |
