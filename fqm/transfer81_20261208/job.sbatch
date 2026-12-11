#!/bin/bash
#SBATCH --job-name=texture_wave81
#SBATCH --partition=fnlp-3090
#SBATCH --nodelist=fnlp-3090-52119
#SBATCH --gres=none
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:20:00
#SBATCH --output=fqm/transfer81_20261208/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer81_20261208/experiment.py freeze
"$py" -u fqm/transfer81_20261208/experiment.py smoke
"$py" -u fqm/transfer81_20261208/experiment.py development
"$py" -u fqm/transfer81_20261208/experiment.py evaluate
