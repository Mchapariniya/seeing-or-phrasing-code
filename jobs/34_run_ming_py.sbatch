#!/bin/bash
#SBATCH --job-name=sm_ming
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/%x_%j.out
set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"; ROOT=$SI_ROOT
export PYTHONNOUSERSITE=1 HF_HOME=$SI_ROOT/models/hf HF_HUB_OFFLINE=1
export PATH=$SI_ENVS/env_ming/bin:$SI_ENVS/env/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1 | tr -dc '0-9'); MEM=${MEM:-0}
if [ "$MEM" -lt 60000 ]; then echo "GPU too small for Ming-Lite-Omni ($MEM MiB); resubmit"; exit 3; fi
cd $SI_REPO/pipeline/si_moments && $SI_ENVS/env_ming/bin/python "$@"
