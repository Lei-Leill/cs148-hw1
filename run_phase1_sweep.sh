#!/bin/zsh

set -euo pipefail

# Phase 1 optimizer sweep for HW1.
# Runs 8 targeted configurations around the current baseline.
#
# Usage:
#   zsh run_phase1_sweep.sh
#
# Notes:
# - Checkpoints are written under checkpoints/phase1_runXX
# - Adjust RUNNER if you want to override the default command prefix

RUNNER="${RUNNER:-uv run}"

run_train() {
  local run_name="$1"
  local learning_rate="$2"
  local warmup_steps="$3"
  local beta1="$4"
  local beta2="$5"
  local epsilon="$6"
  local weight_decay="$7"

  echo "============================================================"
  echo "Starting ${run_name}"
  echo "  lr=${learning_rate} warmup=${warmup_steps} beta1=${beta1} beta2=${beta2} eps=${epsilon} wd=${weight_decay}"
  echo "============================================================"

  ${=RUNNER} eecs148b_hw1/train.py \
    --train-data data/train_ids.npy \
    --valid-data data/valid_ids.npy \
    --checkpoint-dir "checkpoints/${run_name}" \
    --device mps \
    --vocab-size 10000 \
    --context-length 256 \
    --d-model 512 \
    --num-layers 4 \
    --num-heads 8 \
    --batch-size 32 \
    --max-steps 5000 \
    --learning-rate "${learning_rate}" \
    --warmup-steps "${warmup_steps}" \
    --beta1 "${beta1}" \
    --beta2 "${beta2}" \
    --epsilon "${epsilon}" \
    --weight-decay "${weight_decay}" \
    --train-log-interval 10 \
    --eval-interval 100 \
    --eval-batch-size 32 \
    --max-eval-batches 100 \
    --checkpoint-interval 1000 \
    --seed 42
}

run_train "phase1_run01" "6e-4" 100 "0.9" "0.95" "1e-8" "0.003"
run_train "phase1_run02" "6e-4" 200 "0.9" "0.99" "1e-8" "0.01"
run_train "phase1_run03" "8e-4" 100 "0.9" "0.98" "1e-8" "0.005"
run_train "phase1_run04" "8e-4" 200 "0.9" "0.99" "1e-8" "0.003"
run_train "phase1_run05" "1e-3" 100 "0.9" "0.98" "1e-8" "0.01"
run_train "phase1_run06" "1e-3" 200 "0.9" "0.95" "1e-8" "0.005"
run_train "phase1_run07" "1.2e-3" 100 "0.9" "0.99" "1e-8" "0.005"
run_train "phase1_run08" "1.2e-3" 200 "0.9" "0.98" "1e-8" "0.003"

echo "Phase 1 sweep complete."
