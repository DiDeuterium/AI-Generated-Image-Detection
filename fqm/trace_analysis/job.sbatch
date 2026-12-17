#!/bin/bash
#SBATCH --job-name=trace-eval
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%3
#SBATCH --output=fqm/trace_analysis/%A_%a.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
arms=(fusion full rgb_only early_downsample ordinary no_original)
exec "$HOME/miniconda3/envs/CV/bin/python" -u fqm/trace_analysis/run.py "${arms[$SLURM_ARRAY_TASK_ID]}"
