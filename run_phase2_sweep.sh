#!/bin/zsh

set -euo pipefail

# Phase 2 optimizer sweep for HW1.
# This refines around the best region from phase 1:
#   - higher LR helped a lot
#   - beta2 near 0.99 looks best
#   - warmup=100 beat 200 at the top end
#   - weight decay around 0.003-0.005 is promising
#
# Usage:
#   zsh run_phase2_sweep.sh
#
# Notes:
# - Checkpoints are written under checkpoints/phase2_runXX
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

# Control: exact phase 1 winner
run_train "phase2_run01" "1.2e-3" 100 "0.9" "0.99" "1e-8" "0.005"

# Local LR refinement around the winner
run_train "phase2_run02" "1.1e-3" 100 "0.9" "0.99" "1e-8" "0.005"
run_train "phase2_run03" "1.3e-3" 100 "0.9" "0.99" "1e-8" "0.005"

# Warmup refinement
run_train "phase2_run04" "1.2e-3" 150 "0.9" "0.99" "1e-8" "0.005"

# Weight decay refinement around the winner
run_train "phase2_run05" "1.2e-3" 100 "0.9" "0.99" "1e-8" "0.003"
run_train "phase2_run06" "1.2e-3" 100 "0.9" "0.99" "1e-8" "0.007"

# Check whether beta2=0.98 is still competitive in the refined region
run_train "phase2_run07" "1.2e-3" 100 "0.9" "0.98" "1e-8" "0.005"

# Interaction check: higher LR with slightly longer warmup
run_train "phase2_run08" "1.3e-3" 150 "0.9" "0.99" "1e-8" "0.005"

echo "Phase 2 sweep complete."
