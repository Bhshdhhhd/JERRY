#!/usr/bin/env bash
# Train and evaluate a config with several seeds, then summarise mean +/- std across seeds.
#   bash scripts/train/train_seeds.sh                                  # layer1_gaze.yaml, seeds 0 1 2
#   bash scripts/train/train_seeds.sh configs/layer1_gaze.yaml 0 1 2 3
# On an M3 Pro each seed takes about 10-15 minutes.
set -euo pipefail
CONFIG="${1:-configs/layer1_gaze.yaml}"
shift || true
SEEDS="${*:-0 1 2}"
NAME="$(basename "$CONFIG" .yaml)_seeds"
for s in $SEEDS; do
  python scripts/train/train.py --config "$CONFIG" --seed "$s" --name "$NAME"
done
mkdir -p results/seeds
for run in runs/${NAME}_*; do
  python scripts/eval/evaluate_gaze.py --run "$run" --out "results/seeds/$(basename "$run")_eval"
done
python scripts/eval/summarize_seeds.py results/seeds/${NAME}_*_eval.csv
