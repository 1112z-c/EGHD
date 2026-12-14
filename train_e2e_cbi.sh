#!/usr/bin/env bash
set -euo pipefail
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

LOG_FILE="train_E2E_V2_HOS.log"
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "============================================================"
echo "E2E_V2_HOS run started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working directory: $(pwd)"
echo "Physical GPU assignment: GPU 0 (process-local CUDA_VISIBLE_DEVICES=0)"
echo "Log file: ${LOG_FILE}"
echo "============================================================"

CUDA_VISIBLE_DEVICES=0 python run_lsot.py \
  --do_train \
  --model_name E2E_V2_HOS.bin \
  --output_dir ./saved_models_E2E_V2_HOS \
  --train_data_file ../data/processed_train.csv \
  --eval_data_file ../data/processed_val.csv \
  --epochs 20 \
  --max_num_statements 155 \
  --max_tokens_per_statement 20 \
  --train_batch_size 64 \
  --eval_batch_size 32 \
  --func_conv_dim 300 \
  --func_conv_kernel 3 \
  --line_scale 16.0 \
  --line_margin 0.20 \
  --class_aware_sampling \
  --sampler_power 0.25 \
  --max_sampler_pos_weight 4.0 \
  --max_func_pos_weight 10 \
  --auto_tune_thresholds \
  --consistency_weight 0.10 \
  --cbi_weight 0.20 \
  --necessity_weight 0.05 \
  --stability_weight 0.10 \
  --cbi_ramp_epochs 3 \
  --cbi_margin 0.50 \
  --necessity_margin 0.25 \
  --cbi_min_weight 0.10 \
  --cbi_uncertainty_weight 0.50 \
  --cbi_disagreement_weight 0.50 \
  --hard_similarity_weight 0.50 \
  --overlap_weight 0.05 \
  --overlap_ramp_epochs 5 \
  --overlap_margin 0.30 \
  --overlap_topk_pairs 256 \
  --overlap_max_positive_lines 64 \
  --overlap_max_negative_lines 256 \
  --learning_rate 1e-4 \
  --device cuda:0 \
  --seed 123456 \
  --export_train_tsne \
  --fun_tsne_pdf ./saved_models_E2E_V2_HOS/fun_tsne.pdf \
  --line_tsne_pdf ./saved_models_E2E_V2_HOS/line_tsne.pdf \
  --tsne_max_functions_per_class 3000 \
  --tsne_max_lines_per_class 5000 \
  --tsne_perplexity 30

echo "============================================================"
echo "E2E_V2_HOS run finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Full log saved to: ${LOG_FILE}"
echo "============================================================"
