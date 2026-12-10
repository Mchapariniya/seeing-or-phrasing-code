#!/bin/bash
# Template: add the options of your site (partition, account, node exclusions) here or on the sbatch command line, e.g. --partition=<partition>.
# Run from the folder that holds jobs/ (SI_ROOT); SI_REPO, SI_ROOT and SI_ENVS are taken from the environment (steps/2_prepare_data.sh --submit sets them).
#SBATCH --job-name=sm_facecrop
#SBATCH --array=0-19%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/%x_%A_%a.out

set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"

ENV=$SI_ENVS/env
export PATH=$ENV/bin:$PATH

echo "[$(date)] batch ${SLURM_ARRAY_TASK_ID} on $(hostname)"

$ENV/bin/python $SI_REPO/pipeline/si_moments/crop_faces.py \
    --tasks $SI_ROOT/pipeline/manifests/crop_tasks.csv \
    --batch "${SLURM_ARRAY_TASK_ID}" \
    --raw $SI_ROOT/data/raw \
    --natives $SI_ROOT/data/natives_tmp \
    --out $SI_ROOT/data/face_crops \
    --status-dir $SI_ROOT/pipeline/manifests/crop_status \
    --workers 5 --dl-workers 8

echo "[$(date)] batch ${SLURM_ARRAY_TASK_ID} finished"
