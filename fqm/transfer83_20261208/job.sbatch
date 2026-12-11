#!/bin/bash
#SBATCH --job-name=texture_wave83_blend
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=25G
#SBATCH --time=00:50:00
#SBATCH --output=fqm/transfer83_20261208/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer83_20261208/experiment.py development
"$py" -u fqm/transfer83_20261208/experiment.py evaluate
