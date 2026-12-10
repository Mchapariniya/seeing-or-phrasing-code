#!/bin/bash
#SBATCH --job-name=sm_vllmpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/%x_%j.out
# runner for the environment env_vllm (transformers 5, torch 2.13; Gemma 4): sbatch 37_run_vllm_py.sbatch <script.py> [args...]
set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"; ROOT=$SI_ROOT
export PYTHONNOUSERSITE=1 HF_HOME=$SI_ROOT/models/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH=$SI_ENVS/env_vllm/bin:$SI_ENVS/env/bin:$PATH
cd $SI_REPO/pipeline/si_moments
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
S=$1; shift
$SI_ENVS/env_vllm/bin/python "$S" "$@"
