#!/usr/bin/env bash
# Full fair stitch-vs-joint suite on Mac (Molène-matched budget).
#
# Matrix: process ∈ {ar1_filter,gvar,heat,wave} × seed ∈ {0,1,2}
# Protocol: 300 ep ×2, T=500, 50 DDIM steps, K=50, L=12, H=12
# Skips cells that already have metrics.json.
#
# Launch (detached):
#   tmux new-session -d -s gsd_fair 'bash scripts/synthetic/launch_fair_suite_mac.sh'
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
export PYTHONUNBUFFERED=1
export WANDB_ENTITY="${WANDB_ENTITY:-raphaelpellegrin}"
export WANDB_PROJECT="${WANDB_PROJECT:-Graph-signal-diffusion}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"

PY="${PY:-/Users/pellegrinraphael/anaconda3/envs/gsd/bin/python}"
PROCESSES="${PROCESSES:-ar1_filter gvar heat wave}"
SEEDS="${SEEDS:-0 1 2}"
PAST="${PAST:-12}"
FUTURE="${FUTURE:-12}"
EPOCHS="${EPOCHS:-300}"
NUM_T="${NUM_T:-500}"
SAMP_T="${SAMP_T:-50}"
N_SAMPLES="${N_SAMPLES:-50}"
MAX_TRAIN="${MAX_TRAIN:-1024}"
MAX_TEST="${MAX_TEST:-128}"

SUITE_LOG="artifacts/synthetic_temporal_fair_suite/suite.log"
mkdir -p "$(dirname "$SUITE_LOG")"

log() { echo "$*" | tee -a "$SUITE_LOG"; }

out_dir_for() {
  local process="$1" seed="$2"
  echo "artifacts/synthetic_temporal_fair_${process}_L${PAST}H${FUTURE}_s${seed}"
}

# Legacy seed-0 ar1 path from the first fair launch.
legacy_done() {
  local process="$1" seed="$2"
  if [[ "$process" == "ar1_filter" && "$seed" == "0" ]]; then
    [[ -f "artifacts/synthetic_temporal_fair_L12H12_s0/metrics.json" ]]
    return $?
  fi
  return 1
}

is_done() {
  local process="$1" seed="$2"
  local out
  out="$(out_dir_for "$process" "$seed")"
  [[ -f "$out/metrics.json" ]] && return 0
  legacy_done "$process" "$seed"
}

run_one() {
  local process="$1" seed="$2"
  local out
  out="$(out_dir_for "$process" "$seed")"
  mkdir -p "$out"
  log "===== FAIR $(date) process=$process seed=$seed out=$out ====="
  caffeinate -dimsu "$PY" -u scripts/run_synthetic_temporal_stitch.py \
    --device mps \
    --seed "$seed" \
    --process "$process" \
    --past-window "$PAST" \
    --future-window "$FUTURE" \
    --epochs-joint "$EPOCHS" \
    --epochs-h1 "$EPOCHS" \
    --num-timesteps "$NUM_T" \
    --sampling-timesteps "$SAMP_T" \
    --n-samples "$N_SAMPLES" \
    --max-train-windows "$MAX_TRAIN" \
    --max-test-windows "$MAX_TEST" \
    --base-channels 32 \
    --wandb \
    --wandb-group synthetic_temporal_fair \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-entity "$WANDB_ENTITY" \
    --out-dir "$out" \
    >>"$out/run.log" 2>&1
  local ec=$?
  log "===== EXIT process=$process seed=$seed code=$ec $(date) ====="
  return "$ec"
}

log "===== SUITE START $(date) processes=[$PROCESSES] seeds=[$SEEDS] ====="
planned=0
skipped=0
failed=0
ok=0

for process in $PROCESSES; do
  for seed in $SEEDS; do
    planned=$((planned + 1))
    if is_done "$process" "$seed"; then
      log "SKIP $process seed=$seed (metrics.json present)"
      skipped=$((skipped + 1))
      continue
    fi
    if run_one "$process" "$seed"; then
      ok=$((ok + 1))
    else
      failed=$((failed + 1))
      log "FAIL $process seed=$seed — continuing suite"
    fi
  done
done

log "===== SUITE DONE $(date) planned=$planned skipped=$skipped ok=$ok failed=$failed ====="

# Aggregate table if anything finished
"$PY" -u scripts/synthetic/summarize_fair_suite.py \
  --root artifacts \
  --out artifacts/synthetic_temporal_fair_suite/summary.json \
  >>"$SUITE_LOG" 2>&1 || log "summarize failed (non-fatal)"

exit "$([[ "$failed" -eq 0 ]] && echo 0 || echo 1)"
