#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=fqm/logs/pixel_transfer_%A_%a.out
#SBATCH --error=fqm/logs/pixel_transfer_%A_%a.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
arms=(control history_mix)
python -u fqm/transfer_20261127/experiment.py train --arm "${arms[$SLURM_ARRAY_TASK_ID]}"
