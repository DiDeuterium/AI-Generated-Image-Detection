#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=fqm/logs/signed_residual_field_base_%j.out
#SBATCH --error=fqm/logs/signed_residual_field_base_%j.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

run="fqm/runs/signed_residual_field_base_${SLURM_JOB_ID}"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"

python -u fqm/signed_residual_field_base.py --output "$run"
python -u fqm/evaluate_spectral_field_base.py --trained "$run" \
  --reference-evaluation "$reference" --reference-trained "$baseline"
