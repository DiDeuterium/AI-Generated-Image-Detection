#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:15:00
#SBATCH --array=0-4
#SBATCH --output=fqm/transfer265_20261211/slurm-%A_%a.out
set -euo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
py=/remote-home1/qmfan/miniconda3/envs/CV/bin/python
arms=(full early_downsample no_period no_chroma no_pixel_stats)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
"$py" -u fqm/transfer265_20261211/experiment.py smoke "$arm"
"$py" -u fqm/transfer265_20261211/experiment.py train "$arm"
"$py" -u fqm/transfer265_20261211/experiment.py evaluate "$arm"
