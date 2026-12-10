#!/bin/bash
#SBATCH --job-name=sm_g31
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/%x_%j.out
# Gemma 4 31B as a second tuned backbone (train_gemma.py, eval_gemma.py): environment env_vllm (transformers 5, torch 2.13) plus the side
# folder env_vllm_extra (peft, accelerate; installed with --no-deps so that env_vllm itself is unchanged). One H200 (141 GB): the weights
# take 62 GB in bfloat16 and LoRA training needs the activations of 60 layers on top.   sbatch 38_run_gemma_tune.sbatch <script.py> [args...]
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # training peaked at 115.5 of 141 GB in the smoke (8868857): keep fragmentation low
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"; ROOT=$SI_ROOT
export PYTHONNOUSERSITE=1 HF_HOME=$SI_ROOT/models/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH=$SI_ENVS/env_vllm/bin:$SI_ENVS/env/bin:$PATH PYTHONPATH=$SI_ENVS/env_vllm_extra:$SI_REPO/pipeline/si_moments
cd $SI_REPO/pipeline/si_moments
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
S=$1; shift
$SI_ENVS/env_vllm/bin/python "$S" "$@"
