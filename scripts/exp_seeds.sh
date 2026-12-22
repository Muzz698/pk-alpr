#!/usr/bin/env bash
# Extra seeds (1, 2) for Baseline 1 and for synthetic-pretrain -> fine-tune.
# Seed 0 of both already exists. The synthetic pretrained checkpoint is reused, so the
# spread measured here is fine-tuning variance only (not pretraining variance).
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="sqlite:///experiments/mlflow.db" MLFLOW_EXPERIMENT_NAME=pkalpr
RUNS=experiments/runs
PRE=$RUNS/synth_pretrain_yolo11n/weights/best.pt
SEEDS=${SEEDS:-"1 2"}

evaluate() {  # $1 run name, $2 data yaml
  for c in 0.25 0.4 0.5; do
    uv run --offline python scripts/eval_plate_accuracy.py --weights "$RUNS/$1/weights/best.pt" \
      --data "$2" --conf $c --out "$RUNS/$1/plate_eval_v2_conf$c"
  done
}

for s in $SEEDS; do
  echo "== baseline seed $s"
  uv run --offline python scripts/train_char_baseline.py --model weights/yolo11n.pt \
    --data data/raw/p_lpcd/data.yaml --seed $s --name char_baseline_yolo11n_s$s
  evaluate char_baseline_yolo11n_s$s data/raw/p_lpcd/data.yaml

  echo "== synth fine-tune seed $s"
  uv run --offline python scripts/train_char_baseline.py --model "$PRE" \
    --data configs/pr_lpcd_39cls.yaml --seed $s --name synth_ft_yolo11n_s$s
  evaluate synth_ft_yolo11n_s$s configs/pr_lpcd_39cls.yaml
done
echo "== done"
