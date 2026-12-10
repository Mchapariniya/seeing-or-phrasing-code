#!/bin/bash
# Template: add the options of your site (partition, account, node exclusions) here or on the sbatch command line, e.g. --partition=<partition>.
# Run from the folder that holds jobs/ (SI_ROOT); SI_REPO, SI_ROOT and SI_ENVS are taken from the environment (steps/2_prepare_data.sh --submit sets them).
#SBATCH --job-name=sm_omnimedia
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/%x_%A_%a.out

set -euo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"
ENV=$SI_ENVS/env
export PATH=$ENV/bin:$PATH

$ENV/bin/python $SI_REPO/pipeline/si_moments/make_omni_media.py \
    --moment-table $SI_ROOT/pipeline/manifests/moment_table.parquet \
    --manifests $SI_ROOT/pipeline/manifests \
    --upperbody $SI_ROOT/data/upperbody_720p \
    --raw $SI_ROOT/data/raw \
    --acq $SI_ROOT/pipeline/manifests/acquisition_filelist.csv \
    --out $SI_ROOT/data/omni_media \
    --shard "${SLURM_ARRAY_TASK_ID}" --n-shards 4 --workers 14
