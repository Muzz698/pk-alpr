#!/usr/bin/env bash
# Repeat the best recipe (pretrain on synthetic, fine-tune on real + synthetic) with the templates and
# photo effects redrawn from real photos. Same plate counts, epochs, settings and seeds as g_mix, so
# only the synthetic data differs. Safe to re-run: finished trainings are skipped.
# Smoke test: TAG=_smoke N=2800 PRE_EPOCHS=1 EPOCHS=1 SEEDS=0 CLS_N=100 CLS_EPOCHS=1 scripts/exp_templates_v3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="sqlite:///experiments/mlflow.db" MLFLOW_EXPERIMENT_NAME=pkalpr
TAG=${TAG:-}; N=${N:-5000}; PRE_EPOCHS=${PRE_EPOCHS:-25}; EPOCHS=${EPOCHS:-100}; SEEDS=${SEEDS:-"0 1 2"}
CLS_N=${CLS_N:-2500}; CLS_EPOCHS=${CLS_EPOCHS:-20}
RUNS=experiments/runs; DATA=data/processed; PY="uv run --offline python"
SYN=synth_v3$TAG; MIX=mixed_v3$TAG; PRE=g_pretrain3$TAG

once() {  # $1 marker file, then the command; up to 3 attempts
  local mark=$1 try; shift
  if [ -f "$mark" ]; then echo "skip (done): $mark"; return 0; fi
  for try in 1 2 3; do
    if "$@"; then mkdir -p "$(dirname "$mark")"; touch "$mark"; return 0; fi
    echo "Error: attempt $try failed: $mark"; sleep 60
  done
  return 1
}

echo "== data"
once $DATA/$SYN/.done $PY scripts/generate_synthetic.py --n $N --seed 1 --out $DATA/$SYN
$PY scripts/make_mixed_set.py --syn $SYN --out $MIX
echo "== pretrain"
once $RUNS/$PRE/.trained $PY scripts/train_char_baseline.py --model weights/yolo11n.pt --data $DATA/$SYN/data.yaml \
  --epochs $PRE_EPOCHS --name $PRE
for s in $SEEDS; do
  r=g_mix3${TAG}_s$s
  echo "== mixed seed $s"
  once $RUNS/$r/.trained $PY scripts/train_char_baseline.py --model $RUNS/$PRE/weights/best.pt \
    --data $DATA/$MIX/data.yaml --epochs $EPOCHS --seed $s --name $r
  $PY scripts/eval_plate_accuracy.py --weights $RUNS/$r/weights/best.pt --data $DATA/pr_lpcd_grouped/data.yaml \
    --split test --conf 0.5 --device cpu --out $RUNS/$r/test_conf0.5
done
echo "== fancy classifier"
once $RUNS/fancy_cls3$TAG/.trained $PY scripts/train_fancy_classifier.py --n $CLS_N --epochs $CLS_EPOCHS --name fancy_cls3$TAG
echo "== done"
