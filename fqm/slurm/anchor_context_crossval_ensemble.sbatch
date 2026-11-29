#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=fqm/logs/anchor_context_cv_ensemble_%j.out
#SBATCH --error=fqm/logs/anchor_context_cv_ensemble_%j.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

array_id="${1:?Usage: sbatch anchor_context_crossval_ensemble.sbatch TRAIN_ARRAY_ID}"
run="fqm/runs/anchor_context_crossval_${array_id}"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"

python -u fqm/anchor_context_crossval.py ensemble --output "$run" \
  --reference-trained "$baseline" --reference-evaluation "$reference" \
  --candidate "fqm/submissions/exp-anchor-context-5seed5fold-${array_id}.csv"
