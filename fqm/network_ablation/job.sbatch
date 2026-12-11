#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800,fnlp-3090
#SBATCH --exclude=fnlp-3090-52119
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:15:00
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
arms=(full early_stride no_pixel_projections)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    exec python -u fqm/network_ablation/experiment.py "$1" "${arms[${SLURM_ARRAY_TASK_ID}]}"
else
    exec python -u fqm/network_ablation/experiment.py "$@"
fi
