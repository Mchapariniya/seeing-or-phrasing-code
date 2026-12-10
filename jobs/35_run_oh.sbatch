#!/bin/bash
# Template: add the options of your site (partition, account, node exclusions) here or on the sbatch command line, e.g. --partition=<partition>.
# Run from the folder that holds jobs/ (SI_ROOT); SI_REPO, SI_ROOT and SI_ENVS are taken from the environment (steps/2_prepare_data.sh --submit sets them).
#SBATCH --job-name=sm_oh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/%x_%j.out
# OmniHead runner (the OmniHead environment in <root>/omnihead/.pixi, with pandas/pyarrow from env_oh_extra):
#   sbatch 35_run_oh.sbatch <script.py> [args...]
set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"
export PYTHONNOUSERSITE=1 PYTHONPATH=$SI_ROOT/omnihead/src:$SI_ENVS/env_oh_extra:$SI_REPO/pipeline/si_moments
export TORCH_HOME=$SI_ROOT/models/torch_home CHECKPOINTS_DIR=$SI_ROOT/omnihead/checkpoints YOLO_OFFLINE=1 YOLO_CONFIG_DIR=$SI_ROOT/models/torch_home/ultralytics
cd $SI_REPO/pipeline/si_moments
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "TMPDIR=${TMPDIR:-unset}"; df -i ${TMPDIR:-/tmp} | tail -1
S=$1; shift
$SI_ROOT/omnihead/.pixi/envs/cu124/bin/python "$S" "$@"
