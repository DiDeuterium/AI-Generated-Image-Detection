#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=fqm/logs/native_size_balanced_%j.out
#SBATCH --error=fqm/logs/native_size_balanced_%j.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

run="fqm/runs/native_size_balanced_${SLURM_JOB_ID}"
control="fqm/runs/native_patch_mixer_7284/native_patch_mixer_cnn"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"
epochs=({1..24})
evaluation=(--checkpoint-epochs "${epochs[@]}" --reserve-native-1024 --baseline-online 0.787
            --reference-evaluation "$reference" --extra-probe-reference "$baseline")

python -u fqm/train_size_balanced_patch_mixer.py --output "$run"
python -u fqm/evaluate_native_texture_base.py "${evaluation[@]}" \
  --output "$run/control_evaluation" --trained "$control" --training-job 7284
python -u fqm/evaluate_native_texture_base.py "${evaluation[@]}" \
  --output "$run/evaluation" --trained "$run" --training-job "$SLURM_JOB_ID" \
  --comparison-evaluation "$run/control_evaluation"
