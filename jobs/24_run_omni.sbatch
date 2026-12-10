#!/bin/bash
#SBATCH --job-name=sm_omni
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/%x_%j.out
set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"; ROOT=$SI_ROOT
export PYTHONNOUSERSITE=1 HF_HOME=$SI_ROOT/models/hf HF_HUB_OFFLINE=1
export PATH=$SI_ENVS/env/bin:$PATH
cd $SI_REPO/pipeline/si_moments
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$SI_ENVS/env/bin/python run_omni.py "$@"
