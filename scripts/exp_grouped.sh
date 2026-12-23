#!/usr/bin/env bash
# Leak-free rerun: new synthetic plates, PR-LPCD split by plate number, 3 seeds of both models,
# then the fancy-plate classifier. Early stopping uses val; results are reported on test.
# Safe to re-run after a crash: finished stages leave a marker file and are skipped. A crashed training
# restarts from scratch (same seed), up to 3 times. Scoring runs on the CPU so it cannot run out of GPU memory.
# Smoke test: TAG=_smoke N=200 PRE_EPOCHS=1 EPOCHS=1 SEEDS=0 CLS_N=100 CLS_EPOCHS=1 scripts/exp_grouped.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="sqlite:///experiments/mlflow.db" MLFLOW_EXPERIMENT_NAME=pkalpr
TAG=${TAG:-}; N=${N:-5000}; PRE_EPOCHS=${PRE_EPOCHS:-25}; EPOCHS=${EPOCHS:-100}; SEEDS=${SEEDS:-"0 1 2"}
CLS_N=${CLS_N:-2500}; CLS_EPOCHS=${CLS_EPOCHS:-20}
RUNS=experiments/runs; SYN=data/processed/synth_v2$TAG; FAN=data/processed/fancy_read$TAG
REAL=data/processed/pr_lpcd_grouped/data.yaml; PRE=g_pretrain$TAG
PY="uv run --offline python"

once() {  # $1 marker file, then the command
  local mark=$1 try; shift
  if [ -f "$mark" ]; then echo "skip (done): $mark"; return 0; fi
  for try in 1 2 3; do
    if "$@"; then mkdir -p "$(dirname "$mark")"; touch "$mark"; return 0; fi
    echo "Error: attempt $try failed: $mark"; sleep 60
  done
  return 1
}

make_data() {
  $PY scripts/resplit_pr_lpcd.py &&
  $PY scripts/generate_synthetic.py --n $N --seed 1 --out $SYN &&
  $PY scripts/generate_synthetic.py --n $((N / 20)) --seed 77 --only fancy --val-frac 1.0 --out $FAN
}

evaluate() {  # $1 run name
  for c in 0.4 0.5; do
    $PY scripts/eval_plate_accuracy.py --weights "$RUNS/$1/weights/best.pt" --data $REAL --split test \
      --conf $c --device cpu --out "$RUNS/$1/test_conf$c"
  done
  $PY scripts/eval_plate_accuracy.py --weights "$RUNS/$1/weights/best.pt" --data $FAN/data.yaml --split val \
    --conf 0.5 --device cpu --out "$RUNS/$1/fancy_conf0.5"
}

echo "== data"
once $SYN/.done make_data
echo "== pretrain"
once $RUNS/$PRE/.trained $PY scripts/train_char_baseline.py --model weights/yolo11n.pt --data $SYN/data.yaml --epochs $PRE_EPOCHS --name $PRE
evaluate $PRE
for s in $SEEDS; do
  echo "== baseline seed $s"
  once $RUNS/g_base${TAG}_s$s/.trained $PY scripts/train_char_baseline.py --model weights/yolo11n.pt --data $REAL --epochs $EPOCHS --seed $s --name g_base${TAG}_s$s
  evaluate g_base${TAG}_s$s
  echo "== synth fine-tune seed $s"
  once $RUNS/g_synth${TAG}_s$s/.trained $PY scripts/train_char_baseline.py --model $RUNS/$PRE/weights/best.pt --data $REAL --epochs $EPOCHS --seed $s --name g_synth${TAG}_s$s
  evaluate g_synth${TAG}_s$s
done
echo "== fancy classifier"
once $RUNS/fancy_cls_yolo11n$TAG/.trained $PY scripts/train_fancy_classifier.py --n $CLS_N --epochs $CLS_EPOCHS --name fancy_cls_yolo11n$TAG
echo "== done"
