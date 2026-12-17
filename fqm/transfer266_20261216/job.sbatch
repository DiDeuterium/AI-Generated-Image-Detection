#!/bin/bash
#SBATCH --job-name=trace266
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:15:00
#SBATCH --array=0-3
#SBATCH --output=fqm/transfer266_20261216/slurm-%A_%a.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
arms=(rgb_only no_correlation uniform_pool no_local_evidence)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
"$py" -u fqm/transfer266_20261216/experiment.py smoke "$arm"
"$py" -u fqm/transfer266_20261216/experiment.py train "$arm"
"$py" -u fqm/transfer266_20261216/experiment.py evaluate "$arm"
