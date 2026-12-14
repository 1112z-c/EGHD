#!/usr/bin/env bash
set -euo pipefail
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

LOG_FILE="test_E2E_V2_HOS.log"
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "============================================================"
echo "E2E_V2_HOS run started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working directory: $(pwd)"
echo "Physical GPU assignment: GPU 0 (process-local CUDA_VISIBLE_DEVICES=0)"
echo "Log file: ${LOG_FILE}"
echo "============================================================"

CUDA_VISIBLE_DEVICES=0 python run_lsot.py \
  --do_test \
  --checkpoint ./saved_models_E2E_V2_HOS/checkpoint-best/E2E_V2_HOS.bin \
  --threshold_file ./saved_models_E2E_V2_HOS/checkpoint-best/thresholds.json \
  --test_data_file ../data/processed_test.csv \
  --eval_batch_size 32 \
  --func_conv_dim 300 \
  --func_conv_kernel 3 \
  --line_scale 16.0 \
  --line_margin 0.20 \
  --device cuda:0 \
  --seed 123456

echo "============================================================"
echo "E2E_V2_HOS run finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Full log saved to: ${LOG_FILE}"
echo "============================================================"
