#!/bin/bash
#SBATCH --job-name=trace-cal
#SBATCH --partition=fnlp-x090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=fqm/trace_analysis/recalibrate-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
exec "$HOME/miniconda3/envs/CV/bin/python" -u fqm/trace_analysis/recalibrate.py
