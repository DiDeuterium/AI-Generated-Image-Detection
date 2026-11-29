#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=fqm/logs/native_source_exposure_%j.out
#SBATCH --error=fqm/logs/native_source_exposure_%j.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

run="fqm/runs/native_source_exposure_${SLURM_JOB_ID}"
control="fqm/runs/native_patch_mixer_7284/native_patch_mixer_cnn/native_1024"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"

python -u fqm/train_source_exposure.py --output "$run" --matched-reference "$control"
python -u fqm/evaluate_patch_mixer_holdout.py --trained "$run" --source-fold native_1024 \
  --reference-trained "$baseline" --reference-evaluation "$reference" \
  --matched-reference "$control/evaluation"
