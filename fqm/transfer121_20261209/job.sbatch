#!/bin/bash
#SBATCH --job-name=texture_full_raster_average
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=00:55:00
#SBATCH --output=fqm/transfer121_20261209/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
/remote-home1/qmfan/miniconda3/envs/CV/bin/python -u fqm/transfer121_20261209/experiment.py run
