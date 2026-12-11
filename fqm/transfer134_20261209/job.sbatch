#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:15:00
#SBATCH --output=fqm/transfer134_20261209/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer134_20261209/experiment.py smoke expanded_stem_paired_ranking
"$py" -u fqm/transfer134_20261209/experiment.py train expanded_stem_paired_ranking
"$py" -u fqm/transfer134_20261209/experiment.py evaluate expanded_stem_paired_ranking
