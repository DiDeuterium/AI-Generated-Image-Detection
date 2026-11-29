#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:20:00
#SBATCH --array=0-24%4
#SBATCH --output=fqm/logs/anchor_context_cv_train_%A_%a.out
#SBATCH --error=fqm/logs/anchor_context_cv_train_%A_%a.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

seeds=(42 17 43 97 137)
seed="${seeds[$((SLURM_ARRAY_TASK_ID / 5))]}"
fold="$((SLURM_ARRAY_TASK_ID % 5 + 1))"
run="fqm/runs/anchor_context_crossval_${SLURM_ARRAY_JOB_ID}"

python -u fqm/anchor_context_crossval.py train --output "$run" --seed "$seed" --fold "$fold"
