#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=fnlp-x090,fnlp-a800,fnlp-3090
#SBATCH --exclude=fnlp-3090-52119
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=fqm/transfer45_20261204/diag_gap-%j.out
#SBATCH --error=fqm/transfer45_20261204/diag_gap-%j.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python -c "import torch; assert torch.cuda.is_available()" || { echo "no cuda" >&2; exit 1; }
python -c "import torch; print('gpu', torch.cuda.get_device_name(0))"
python -u fqm/transfer45_20261204/diagnose_gap.py
