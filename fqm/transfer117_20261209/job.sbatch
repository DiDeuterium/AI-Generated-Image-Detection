#!/bin/bash
#SBATCH --job-name=texture_statistic_control
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=02:15:00
#SBATCH --output=fqm/transfer117_20261209/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer117_20261209/experiment.py smoke within_label_statistic_control
"$py" -u fqm/transfer117_20261209/experiment.py train within_label_statistic_control
"$py" -u fqm/transfer117_20261209/experiment.py evaluate within_label_statistic_control
