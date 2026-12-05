#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800,fnlp-3090
#SBATCH --exclude=fnlp-3090-52119
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
stage=$1
shift
runner=(python -u fqm/transfer49_20261205/experiment.py)
if [[ "$stage" == smoke || "$stage" == train ]]; then
    arms=(new_seed404 broad_geometry fractional_periods wide_codec)
    "${runner[@]}" "$stage" "${arms[${SLURM_ARRAY_TASK_ID:?}]}" "$@"
else
    "${runner[@]}" "$stage" "$@"
fi
