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
round=fqm/transfer5_20261127
runner=(python -u "$round/experiment.py")
protocol=(--protocol "$round/protocol")
objectives=(cross_entropy source_rank)

run_probe() {
    "${runner[@]}" probe "${protocol[@]}" --objective "$@"
}

case "${1:?Specify the stage}" in
    probe)
        run_probe "${objectives[${SLURM_ARRAY_TASK_ID:?The probe requires a Slurm array}]}"
        ;;
    finalize|evaluate)
        "${runner[@]}" "$1" "${protocol[@]}"
        ;;
    smoke)
        for objective in "${objectives[@]}"; do
            run_probe "$objective" --smoke
        done
        "${runner[@]}" train "${protocol[@]}" --smoke
        "${runner[@]}" finalize "${protocol[@]}" --help
        "${runner[@]}" evaluate "${protocol[@]}" --help
        ;;
    *)
        echo "Unknown stage $1" >&2
        exit 2
        ;;
esac
