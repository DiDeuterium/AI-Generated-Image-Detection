#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:15:00
#SBATCH --output=fqm/transfer263_20261211/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer263_20261211/experiment.py smoke four_path_single_model
"$py" -u fqm/transfer263_20261211/experiment.py train four_path_single_model
"$py" -u fqm/transfer263_20261211/experiment.py evaluate four_path_single_model
