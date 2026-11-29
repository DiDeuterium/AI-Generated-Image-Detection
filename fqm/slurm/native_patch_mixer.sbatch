#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=fqm/logs/native_patch_mixer_%A_%a.out
#SBATCH --error=fqm/logs/native_patch_mixer_%A_%a.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

variants=(native_patch_transformer native_patch_mixer_cnn)
variant="${variants[$SLURM_ARRAY_TASK_ID]}"
root="fqm/runs/native_patch_mixer_${SLURM_ARRAY_JOB_ID}"
trained="$root/$variant"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"
spatial="fqm/runs/spatial_spectrum_texture_7271/spatial_spectrum_texture/evaluation"
epochs=({1..24})

python -u fqm/native_patch_mixer.py --variant "$variant" --output "$trained"
python -u fqm/evaluate_native_texture_base.py \
  --output "$trained/evaluation" --trained "$trained" --training-job "$SLURM_JOB_ID" \
  --checkpoint-epochs "${epochs[@]}" --reference-evaluation "$reference" --baseline-online 0.787 \
  --extra-probe-reference "$baseline" --comparison-evaluation "$spatial"
python -u fqm/evaluate_patch_mixer_holdout.py --trained "$trained" \
  --reference-trained "$baseline" --reference-evaluation "$reference"
