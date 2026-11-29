#!/bin/bash
#SBATCH --job-name=newds2
#SBATCH --partition=fnlp-3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=fqm/logs/new_dataset_grouped_%j.out
#SBATCH --error=fqm/logs/new_dataset_grouped_%j.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

# 按“来源分组”做验证：留出的折里包含训练中从未出现过的来源组（原始尺寸 / 采集管线）
for fold in 0 1 2; do
  for tag in hard hard_noprior; do
    python -u fqm/train.py \
      --config "fqm/configs/new_dataset_${tag}.json" \
      --splits "dataset-new/folds_grouped/fold${fold}.csv" \
      --run-name "${tag}_g${fold}"
  done
done

python -u - <<'PY'
import json, statistics
from pathlib import Path
for tag in ('hard', 'hard_noprior'):
    accs, aurocs = [], []
    for fold in range(3):
        p = Path(f'fqm/runs/new_dataset_grouped/{tag}_g{fold}/results.json')
        if not p.exists():
            print('missing', p); continue
        d = json.loads(p.read_text())
        accs.append(d['val_orig']['accuracy']); aurocs.append(d['val_orig']['auroc'])
        print(f"{tag} fold{fold}: ep {d['best_epoch']:2d} acc {accs[-1]:.4f} auroc {aurocs[-1]:.4f}")
    if accs:
        print(f'{tag}: acc {statistics.mean(accs):.4f} +- {statistics.stdev(accs):.4f} | '
              f'auroc {statistics.mean(aurocs):.4f}')
PY

# 诊断（不参与选择）：在真实测试集上看迁移表现
for fold in 0 1 2; do
  for tag in hard hard_noprior; do
    python -u fqm/predict.py \
      --config "fqm/configs/new_dataset_${tag}.json" \
      --checkpoint "fqm/runs/new_dataset_grouped/${tag}_g${fold}/best.pt" \
      --template dataset-new/sample_submission.csv \
      --output "fqm/runs/new_dataset_grouped/${tag}_g${fold}/scores.csv"
  done
done
python -u fqm/score_new_test.py fqm/runs/new_dataset_grouped/*/scores.csv
