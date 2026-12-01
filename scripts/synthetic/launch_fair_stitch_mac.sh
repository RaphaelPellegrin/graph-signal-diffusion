#!/usr/bin/env bash
# Fair stitch-vs-joint protocol on Mac (Molène-matched budget).
# Survives Cursor disconnects when launched inside tmux.
#
# Usage:
#   SEED=1 bash scripts/synthetic/launch_fair_stitch_mac.sh
#   SEEDS="1 2" bash scripts/synthetic/launch_fair_stitch_mac.sh   # sequential
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export WANDB_ENTITY="${WANDB_ENTITY:-raphaelpellegrin}"
export WANDB_PROJECT="${WANDB_PROJECT:-Graph-signal-diffusion}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"

PY="${PY:-/Users/pellegrinraphael/anaconda3/envs/gsd/bin/python}"

run_one() {
  local seed="$1"
  local out="${OUT_PREFIX:-artifacts/synthetic_temporal_fair_L12H12}_s${seed}"
  mkdir -p "$out"
  echo "===== FAIR LAUNCH $(date) OUT=$out SEED=$seed =====" | tee -a "$out/run.log"
  caffeinate -dimsu "$PY" -u scripts/run_synthetic_temporal_stitch.py \
    --device mps \
    --seed "$seed" \
    --process ar1_filter \
    --past-window 12 \
    --future-window 12 \
    --epochs-joint 300 \
    --epochs-h1 300 \
    --num-timesteps 500 \
    --sampling-timesteps 50 \
    --n-samples 50 \
    --max-train-windows 1024 \
    --max-test-windows 128 \
    --base-channels 32 \
    --wandb \
    --wandb-group synthetic_temporal_fair \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-entity "$WANDB_ENTITY" \
    --out-dir "$out" \
    >>"$out/run.log" 2>&1
  local ec=$?
  echo "===== FAIR EXIT seed=$seed code=$ec $(date) =====" | tee -a "$out/run.log"
  return "$ec"
}

SEEDS_LIST="${SEEDS:-${SEED:-0}}"
ec_all=0
for seed in $SEEDS_LIST; do
  if ! run_one "$seed"; then
    ec_all=$?
    echo "seed $seed failed with $ec_all" >&2
  fi
done
exit "$ec_all"
