#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=fqm/logs/pixel_transfer4_retry1_probe_%A_%a.out
#SBATCH --error=fqm/logs/pixel_transfer4_retry1_probe_%A_%a.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
normalizations=(batch group1 group8)
python -u fqm/transfer4_20261127/experiment.py probe --normalization "${normalizations[$SLURM_ARRAY_TASK_ID]}" --protocol fqm/transfer4_20261127/protocol_retry1
