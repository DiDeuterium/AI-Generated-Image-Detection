#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090
#SBATCH --nodelist=fnlp-3090-52119
#SBATCH --gres=none
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python -u fqm/transfer57_20261205/experiment.py "$@"
