#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
runner=(python -u fqm/transfer34_20261128/experiment.py)
if [[ "$1" == array ]]; then
    shift
    arms=(source_hierarchy patch_exchange)
    "${runner[@]}" train --arm "${arms[${SLURM_ARRAY_TASK_ID:?Missing array index}]}" "$@"
else
    "${runner[@]}" "$@"
fi
