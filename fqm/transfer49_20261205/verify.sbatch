#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800,fnlp-3090
#SBATCH --exclude=fnlp-3090-52119
#SBATCH --nodelist=fnlp-3090-52118
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u fqm/transfer49_20261205/verify_winner.py
