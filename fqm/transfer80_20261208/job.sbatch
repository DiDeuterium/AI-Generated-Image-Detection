#!/bin/bash
#SBATCH --job-name=texture_wave80
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=fqm/transfer80_20261208/slurm-%A_%a.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
arms=(phase_downsample mixed_resize shared_processing)
arm="${arms[$SLURM_ARRAY_TASK_ID]}"
"$python" -u fqm/transfer80_20261208/experiment.py smoke "$arm"
"$python" -u fqm/transfer80_20261208/experiment.py train "$arm"
"$python" -u fqm/transfer80_20261208/experiment.py evaluate "$arm"
