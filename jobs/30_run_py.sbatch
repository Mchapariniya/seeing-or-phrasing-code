#!/bin/bash
# Template: add the options of your site (partition, account, node exclusions) here or on the sbatch command line, e.g. --partition=<partition>.
# Run from the folder that holds jobs/ (SI_ROOT); SI_REPO, SI_ROOT and SI_ENVS are taken from the environment (steps/2_prepare_data.sh --submit sets them).
#SBATCH --job-name=sm_py
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/logs/%x_%j.out
# generic runner for the shared env: sbatch 30_run_py.sbatch <script.py> [args...]
set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"
export PYTHONNOUSERSITE=1 HF_HOME=$SI_ROOT/models/hf HF_HUB_OFFLINE=1
export PATH=$SI_ENVS/env/bin:$PATH
cd $SI_REPO/pipeline/si_moments
S=$1; shift
$SI_ENVS/env/bin/python "$S" "$@"
