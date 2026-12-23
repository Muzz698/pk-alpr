#!/usr/bin/env bash
# Third model for Experiment 3: fine-tune the synthetic-pretrained checkpoint on real AND synthetic plates
# together, so it does not forget fancy and non-Punjab plates. Run exp_grouped.sh first.
# Control with the same steps per epoch but no synthetic plates: SET=real_x2 NAME=ctrl scripts/exp_mixed.sh
# Baseline with matched steps, no synthetic pretraining:
#   SET=real_x2 NAME=base2 INIT=weights/yolo11n.pt scripts/exp_mixed.sh
# Safe to re-run: finished trainings are skipped. Smoke test: TAG=_smoke EPOCHS=1 SEEDS=0 scripts/exp_mixed.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_TRACKING_URI="sqlite:///experiments/mlflow.db" MLFLOW_EXPERIMENT_NAME=pkalpr
SET=${SET:-mixed_v1}; NAME=${NAME:-mix}; TAG=${TAG:-}; EPOCHS=${EPOCHS:-100}; SEEDS=${SEEDS:-"0 1 2"}
RUNS=experiments/runs; DATA=data/processed; PY="uv run --offline python"
INIT=${INIT:-$RUNS/g_pretrain/weights/best.pt}

score() { # run, data, split, conf, output name
  $PY scripts/eval_plate_accuracy.py --weights $RUNS/$1/weights/best.pt --data $DATA/$2/data.yaml \
    --split $3 --conf $4 --device cpu --out $RUNS/$1/$5
}

echo "== data"
$PY scripts/make_mixed_set.py
for s in $SEEDS; do
  r=g_${NAME}${TAG}_s$s
  echo "== $NAME seed $s"
  for try in 1 2 3; do
    [ -f $RUNS/$r/.trained ] && break
    if $PY scripts/train_char_baseline.py --model $INIT --data $DATA/$SET/data.yaml \
      --epochs $EPOCHS --seed $s --name $r; then touch $RUNS/$r/.trained; else echo "Error: attempt $try failed"; sleep 60; fi
  done
  [ -f $RUNS/$r/.trained ]
  score $r pr_lpcd_grouped test 0.4 test_conf0.4
  score $r pr_lpcd_grouped test 0.5 test_conf0.5
  score $r fancy_read val 0.5 fancy_conf0.5
  score $r synth_v2 val 0.5 synthval_conf0.5
done
echo "== earlier models on synthetic val plates (all templates)"
if [ -z "$TAG" ] && [ "$NAME" = mix ]; then
  for r in g_pretrain g_base_s0 g_base_s1 g_base_s2 g_synth_s0 g_synth_s1 g_synth_s2; do
    score $r synth_v2 val 0.5 synthval_conf0.5
  done
fi
echo "== done"
