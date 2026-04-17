#!/bin/zsh

set -euo pipefail

# Phase 3 optimizer sweep for HW1.
# This refines around the best region from phase 2:
#   - lr around 1.3e-3
#   - warmup around 150
#   - beta2 fixed at 0.99
#   - weight decay fixed at 0.005
#
# Usage:
#   zsh run_phase3_sweep.sh
#
# Notes:
# - Checkpoints are written under checkpoints/phase3_runXX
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

# Control: exact phase 2 winner
run_train "phase3_run01" "1.3e-3" 150 "0.9" "0.99" "1e-8" "0.005"

# Local LR refinement
run_train "phase3_run02" "1.25e-3" 150 "0.9" "0.99" "1e-8" "0.005"
run_train "phase3_run03" "1.35e-3" 150 "0.9" "0.99" "1e-8" "0.005"

# Warmup refinement
run_train "phase3_run04" "1.3e-3" 125 "0.9" "0.99" "1e-8" "0.005"
run_train "phase3_run05" "1.3e-3" 175 "0.9" "0.99" "1e-8" "0.005"

# Interaction checks between LR and warmup
run_train "phase3_run06" "1.35e-3" 175 "0.9" "0.99" "1e-8" "0.005"
run_train "phase3_run07" "1.25e-3" 125 "0.9" "0.99" "1e-8" "0.005"

# Beta1 check
run_train "phase3_run08" "1.3e-3" 150 "0.95" "0.99" "1e-8" "0.005"

# Epsilon checks
run_train "phase3_run09" "1.3e-3" 150 "0.9" "0.99" "1e-9" "0.005"
run_train "phase3_run10" "1.3e-3" 150 "0.9" "0.99" "1e-7" "0.005"

echo "Phase 3 sweep complete."
