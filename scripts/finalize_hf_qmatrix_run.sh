#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${1:?base shard directory is required}"
MERGED_DIR="${2:?merged output directory is required}"
PYTHON_BIN="${PYTHON_BIN:-/home/jiangbaoyang/anaconda3/envs/qwenscope/bin/python}"
WAIT_SECONDS="${WAIT_SECONDS:-60}"
MAX_CLUSTERS="${MAX_CLUSTERS:-64}"
CLUSTER_FEATURES_PER_BLOCK="${CLUSTER_FEATURES_PER_BLOCK:-256}"
N_GROUPS_MAX="${N_GROUPS_MAX:-256}"
NMF_FEATURES_PER_BLOCK="${NMF_FEATURES_PER_BLOCK:-512}"
SESSIONS="${SESSIONS:-mscdm_qm_s0 mscdm_qm_s1 mscdm_qm_s2 mscdm_qm_s3 mscdm_qm_s4 mscdm_qm_s5 mscdm_qm_s6}"
LOG_DIR="$BASE_DIR/logs"
LOG_FILE="$LOG_DIR/finalize.log"

mkdir -p "$LOG_DIR"

{
  date
  echo "waiting_for_extraction_shards"
  while true; do
    alive=0
    for session in $SESSIONS; do
      if tmux has-session -t "$session" 2>/dev/null; then
        alive=1
      fi
    done
    if [ "$alive" -eq 0 ]; then
      break
    fi
    sleep "$WAIT_SECONDS"
  done

  date
  echo "extraction_sessions_done"
  if grep -R -E 'Traceback|RuntimeError|CUDA out of memory' "$LOG_DIR"/shard_*.log; then
    echo "shard_error_detected"
    exit 1
  fi

  "$PYTHON_BIN" scripts/build_hf_qmatrix.py \
    --mode merge \
    --merge-input-glob "$BASE_DIR/shard_*" \
    --output-dir "$MERGED_DIR"

  "$PYTHON_BIN" scripts/build_hf_qmatrix.py \
    --mode cluster \
    --output-dir "$MERGED_DIR" \
    --max-clusters "$MAX_CLUSTERS" \
    --cluster-features-per-block "$CLUSTER_FEATURES_PER_BLOCK"

  "$PYTHON_BIN" scripts/build_hf_qmatrix.py \
    --mode qmatrix \
    --output-dir "$MERGED_DIR" \
    --n-groups-max "$N_GROUPS_MAX" \
    --nmf-features-per-block "$NMF_FEATURES_PER_BLOCK"

  date
  echo "finalize_done"
} >> "$LOG_FILE" 2>&1
