#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=fqm/logs/pixel_transfer4_retry1_eval_%j.out
#SBATCH --error=fqm/logs/pixel_transfer4_retry1_eval_%j.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u fqm/transfer4_20261127/experiment.py evaluate --protocol fqm/transfer4_20261127/protocol_retry1
