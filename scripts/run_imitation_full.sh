#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
RESULTS_DIR="${RESULTS_DIR:-results}"
EPISODES="${EPISODES:-300}"
MAX_ACTIONS="${MAX_ACTIONS:-50}"
REPETITIONS="${REPETITIONS:-10}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-120}"
IMITATION_EPISODES="${IMITATION_EPISODES:-30}"
IMITATION_WEIGHT="${IMITATION_WEIGHT:-6.0}"
SKIP_MUTANT_GENERATION="${SKIP_MUTANT_GENERATION:-0}"

mkdir -p "$RESULTS_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="$RESULTS_DIR/run_imitation_full_$STAMP.log"

run_step() {
  local name="$1"
  shift
  echo "[$(date -Is)] START $name" | tee -a "$LOG_PATH"
  "$PYTHON" "$@" 2>&1 | tee -a "$LOG_PATH"
  echo "[$(date -Is)] END $name" | tee -a "$LOG_PATH"
}

run_step "compile" -m compileall src scripts

if [[ "$SKIP_MUTANT_GENERATION" != "1" ]]; then
  run_step "generate-mutants" -m graphtest.generate_mutants --per-game 100 --clean
fi

export GRAPHTEST_QTABLES="$ROOT/$RESULTS_DIR/rl_qtables.json"

run_step "train-rl" \
  -m graphtest.train_rl \
  --agents flat_rl graph_rl graph_masked_rl graph_temporal_rl graph_imitation_rl \
  --episodes "$EPISODES" \
  --max-actions "$MAX_ACTIONS" \
  --imitation-episodes "$IMITATION_EPISODES" \
  --imitation-weight "$IMITATION_WEIGHT" \
  --results-dir "$RESULTS_DIR" \
  --output "$RESULTS_DIR/rl_qtables.json" \
  --label rl_training_final_full

run_step "run-evaluation" \
  -m graphtest.runner \
  --corpus generated \
  --agents random scripted structured lap_matrix graph flat_rl graph_rl graph_masked_rl graph_temporal_rl graph_imitation_rl \
  --repetitions "$REPETITIONS" \
  --max-actions "$MAX_ACTIONS" \
  --timeout-seconds "$TIMEOUT_SECONDS" \
  --results-dir "$RESULTS_DIR" \
  --label reviewer_final_full

run_step "reviewer-analysis" \
  -m graphtest.reviewer_analysis \
  "$RESULTS_DIR/latest_sessions.csv" \
  --manifest mutants/manifest.csv \
  --output "$RESULTS_DIR/reviewer_grade_analysis_graph_imitation_rl.md" \
  --primary-agent graph_imitation_rl

run_step "verify-results" \
  scripts/verify_imitation_results.py \
  --results-dir "$RESULTS_DIR" \
  --manifest mutants/manifest.csv \
  --expected-agents 10 \
  --expected-mutants 300 \
  --expected-repetitions "$REPETITIONS"

echo "Completed. Log: $LOG_PATH"
