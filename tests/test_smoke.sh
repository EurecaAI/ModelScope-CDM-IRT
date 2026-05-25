#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
WORK="/tmp/sgca_capability_smoke"
rm -rf "$WORK"
mkdir -p "$WORK"

python "$ROOT/examples/make_toy_sgca_output.py" --output-dir "$WORK/sgca_output" --n 48 --width 64 --chunks 3 --seed 123

python -m sgca_capability.pipeline \
  --output-dir "$WORK/sgca_output" \
  --mode full \
  --features-per-block 16 \
  --n-groups-max 8 \
  --sample-topk-features 16 \
  --df-min-count 1 \
  --df-max-frac 1.0 \
  --ard-max-iter 30 \
  --ard-warmup-iter 5 \
  --ard-diagnostic-every 10 \
  --min-group-size 2 \
  --batch-size 16

python -m sgca_capability.pipeline \
  --output-dir "$WORK/sgca_output" \
  --mode rerun-cached \
  --n-groups-max 8 \
  --sample-topk-features 16 \
  --ard-max-iter 20 \
  --ard-warmup-iter 5 \
  --ard-diagnostic-every 10 \
  --min-group-size 2

python "$ROOT/examples/make_toy_responses.py" \
  --q-matrix "$WORK/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv" \
  --out "$WORK/responses.csv" \
  --n-respondents 10

python -m sgca_capability.psychometrics \
  --q-matrix "$WORK/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv" \
  --responses "$WORK/responses.csv" \
  --out-dir "$WORK/psychometrics" \
  --analysis all \
  --cdm-max-attributes 5 \
  --irt-max-iter 200 \
  --cdm-max-iter 80

test -f "$WORK/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv"
test -f "$WORK/sgca_output/ard_nmf_sae_multihot_groups/COVERAGE_REPAIR_REPORT.json"
test -f "$WORK/psychometrics/irt/irt_item_parameters.csv"
test -f "$WORK/psychometrics/cdm/cdm_item_parameters.csv"
echo "Smoke test passed: $WORK"
