#!/bin/bash
#SBATCH --job-name=texture_whole_native_raster
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=34G
#SBATCH --time=03:30:00
#SBATCH --output=fqm/transfer120_20261209/slurm-%j.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
"$py" -u fqm/transfer120_20261209/experiment.py smoke whole_native_raster
"$py" -u fqm/transfer120_20261209/experiment.py train whole_native_raster
"$py" -u fqm/transfer120_20261209/experiment.py evaluate whole_native_raster
