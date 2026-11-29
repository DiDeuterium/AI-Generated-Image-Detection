#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -eo pipefail

cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
round=fqm/transfer17_20261127
runner=(python -u "$round/experiment.py")
protocol=(--protocol "$round/protocol")
arms=(baseline_seed17 delayed_seed17 delayed_two_seed42)

case "$1" in
    smoke)
        for arm in "${arms[@]}"; do
            "${runner[@]}" train "${protocol[@]}" --arm "$arm" --smoke
        done
        ;;
    train)
        "${runner[@]}" train "${protocol[@]}" --arm "${arms[${SLURM_ARRAY_TASK_ID:?Missing array index}]}"
        ;;
    evaluate)
        "${runner[@]}" evaluate "${protocol[@]}"
        ;;
    *)
        echo "Unknown stage $1" >&2
        exit 2
        ;;
esac
