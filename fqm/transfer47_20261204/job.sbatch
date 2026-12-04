#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800,fnlp-3090
#SBATCH --exclude=fnlp-3090-52119
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=fqm/transfer47_20261204/slurm-%j.out
#SBATCH --error=fqm/transfer47_20261204/slurm-%j.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
echo "node: $(hostname) partition: ${SLURM_JOB_PARTITION:-?} slurm CVD=${CUDA_VISIBLE_DEVICES:-unset}"
python -c "import torch; assert torch.cuda.is_available()" || { echo "no healthy GPU" >&2; exit 1; }
python -c "import torch; print('using GPU', torch.cuda.get_device_name(0))"
round=fqm/transfer47_20261204
mkdir -p "$round/protocol"
for arm in gap_pure_101 gap_pure_202 gap_pure_303; do
  rm -rf "$round/protocol/smoke/$arm"
  python -u "$round/experiment.py" smoke "$arm"
done
for arm in gap_pure_101 gap_pure_202 gap_pure_303; do
  if [ -f "$round/protocol/$arm/lock.json" ]; then
    echo "skip $arm (already locked)"
    continue
  fi
  rm -rf "$round/protocol/$arm"
  python -u "$round/experiment.py" train "$arm"
done
if [ ! -f "$round/protocol/test_results.json" ]; then
  python -u "$round/experiment.py" evaluate
fi
