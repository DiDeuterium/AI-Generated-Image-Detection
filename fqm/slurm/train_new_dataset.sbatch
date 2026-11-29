#!/bin/bash
#SBATCH --job-name=newds
#SBATCH --partition=fnlp-3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=fqm/logs/new_dataset_%j.out
#SBATCH --error=fqm/logs/new_dataset_%j.err
set -eo pipefail
cd /remote-home1/qmfan/AI-Generated-Image-Detection
source /remote-home1/qmfan/miniconda3/etc/profile.d/conda.sh
conda activate CV
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

# 归一化统计：用全部 8,000 张（不使用任何标签）算一次，5 折共用，避免折间不一致
python -u - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'fqm')
from ssd.data import compute_norm_stats, read_splits, save_norm_stats
rows, val = read_splits(Path('dataset-new/train_val.csv'), Path('dataset-new'))
stats = compute_norm_stats(rows + val, 320, 352, 8)
save_norm_stats(stats, Path('fqm/configs/norm_stats_new_dataset.json'))
print('[norm]', stats)
PY

# 5 折交叉验证 x 2 组配方
#   plain    : 旧配方（无重采样增强），对照组
#   resample : 加随机重采样（0.5–1.6x, LANCZOS），抹掉 2x2 上采样网格这条捷径
for fold in 0 1 2 3 4; do
  for tag in plain resample; do
    python -u fqm/train.py \
      --config "fqm/configs/new_dataset_${tag}.json" \
      --splits "dataset-new/folds/fold${fold}.csv" \
      --run-name "new_${tag}_f${fold}"
  done
done

# 汇总 5 折均值±标准差
python -u - <<'PY'
import json, statistics
from pathlib import Path
for tag in ('plain', 'resample'):
    accs, aurocs = [], []
    for fold in range(5):
        path = Path(f'fqm/runs/new_dataset/new_{tag}_f{fold}/results.json')
        if not path.exists():
            print(f'missing {path}')
            continue
        data = json.loads(path.read_text())
        accs.append(data['val_orig']['accuracy'])
        aurocs.append(data['val_orig']['auroc'])
        print(f"{tag} fold{fold}: epoch {data['best_epoch']:2d} acc {accs[-1]:.4f} auroc {aurocs[-1]:.4f}")
    if accs:
        print(f'{tag}: acc {statistics.mean(accs):.4f} +- {statistics.stdev(accs):.4f} | '
              f'auroc {statistics.mean(aurocs):.4f} +- {statistics.stdev(aurocs):.4f}')
PY

# 诊断：把测试集预测按审计映射对到旧图上，仅用于事后归因，不参与任何选择
for fold in 0 1 2 3 4; do
  for tag in plain resample; do
    python -u fqm/predict.py \
      --config "fqm/configs/new_dataset_${tag}.json" \
      --checkpoint "fqm/runs/new_dataset/new_${tag}_f${fold}/best.pt" \
      --template dataset-new/sample_submission.csv \
      --output "fqm/runs/new_dataset/new_${tag}_f${fold}/scores.csv"
  done
done
python -u fqm/score_new_test.py fqm/runs/new_dataset/new_*_f*/scores.csv
