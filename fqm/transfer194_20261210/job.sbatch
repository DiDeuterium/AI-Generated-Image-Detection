#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:15:00
#SBATCH --output=fqm/transfer194_20261210/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer194_20261210/experiment.py smoke local_bispectral_phase
"$py" -u fqm/transfer194_20261210/experiment.py train local_bispectral_phase
"$py" -u fqm/transfer194_20261210/experiment.py evaluate local_bispectral_phase
