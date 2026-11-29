#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090,fnlp-a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=fqm/logs/spatial_multiband_ema_%j.out
#SBATCH --error=fqm/logs/spatial_multiband_ema_%j.err
set -eo pipefail
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/fqm/runs/lqy_source_b23beec:$PWD"

run="fqm/runs/spatial_multiband_ema_${SLURM_JOB_ID}"
baseline="fqm/runs/anchor_context_texture_7200/anchor_context"
reference="fqm/runs/balanced_anchor_context_texture_7202/reselect_7200"
spatial="fqm/runs/spatial_spectrum_texture_7271/spatial_spectrum_texture/evaluation"
epochs=({1..24})
evaluation=(--trained "$run" --training-job "$SLURM_JOB_ID" --checkpoint-epochs "${epochs[@]}"
            --reference-evaluation "$reference" --baseline-online 0.787 --extra-probe-reference "$baseline")

python -u fqm/spatial_multiband_fusion.py --output "$run" --ema-decay 0.999
python -u fqm/evaluate_native_texture_base.py "${evaluation[@]}" \
  --output "$run/evaluation" --comparison-evaluation "$spatial"
python -u fqm/evaluate_native_texture_base.py "${evaluation[@]}" \
  --output "$run/evaluation_ema" --weights ema --comparison-evaluation "$run/evaluation"
