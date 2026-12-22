#!/usr/bin/env bash
# Experiment 2: synthetic pretraining -> fine-tune on PR-LPCD, compared with the from-COCO baseline.
# Same fine-tune settings as the baseline (100 epochs, patience 25, imgsz 512, seed 0).
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="sqlite:///experiments/mlflow.db" MLFLOW_EXPERIMENT_NAME=pkalpr
RUNS=experiments/runs
N=${N:-5000}
PRE_EPOCHS=${PRE_EPOCHS:-25}

echo "== 1/5 generate $N synthetic plates"
[ -f data/processed/synth_5k/meta.jsonl ] || \
  uv run --offline python scripts/generate_synthetic.py --n "$N" --seed 1 --out data/processed/synth_5k

echo "== 2/5 pretrain on synthetic ($PRE_EPOCHS epochs)"
uv run --offline python scripts/train_char_baseline.py --model weights/yolo11n.pt \
  --data data/processed/synth_5k/data.yaml --epochs "$PRE_EPOCHS" --name synth_pretrain_yolo11n

echo "== 3/5 zero-shot: synthetic-only model on real PR-LPCD val"
uv run --offline python scripts/eval_plate_accuracy.py --weights $RUNS/synth_pretrain_yolo11n/weights/best.pt \
  --data configs/pr_lpcd_39cls.yaml --conf 0.4 --out $RUNS/synth_pretrain_yolo11n/plate_eval_real_zeroshot

echo "== 4/5 fine-tune on PR-LPCD"
uv run --offline python scripts/train_char_baseline.py --model $RUNS/synth_pretrain_yolo11n/weights/best.pt \
  --data configs/pr_lpcd_39cls.yaml --name synth_ft_yolo11n

echo "== 5/5 evaluate fine-tuned model"
for c in 0.25 0.4 0.5; do
  uv run --offline python scripts/eval_plate_accuracy.py --weights $RUNS/synth_ft_yolo11n/weights/best.pt \
    --data configs/pr_lpcd_39cls.yaml --conf $c --out $RUNS/synth_ft_yolo11n/plate_eval_conf$c
done
echo "== done"
