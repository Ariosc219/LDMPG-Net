#!/usr/bin/env bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

find_default_gpt2_path() {
  local candidate
  for candidate in \
    "${PROJECT_DIR}/../gpt2/local_gpt2" \
    "${PROJECT_DIR}/../local_gpt2" \
    "${PROJECT_DIR}/local_gpt2"; do
    if [[ -d "${candidate}" ]]; then
      (cd "${candidate}" && pwd)
      return
    fi
  done
  printf '%s\n' "${PROJECT_DIR}/../gpt2/local_gpt2"
}

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-LDMPG-Net}"
WANDB_FLAG="${WANDB_FLAG:-1}"
OFFLINE="${OFFLINE:-0}"
if [[ -z "${GPT2_PATH:-}" || ! -d "${GPT2_PATH}" ]]; then
  GPT2_PATH="$(find_default_gpt2_path)"
fi
WD_PROJECT=""
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OTHERS_RESULTS_PATH="${OTHERS_RESULTS_PATH:-./m4_results/${WD_PROJECT}/Others/${MODEL}_${RUN_TAG}}"

COMMON_ARGS=(
  --task_name short_term_forecast
  --is_training 1
  --model "${MODEL}"
  --data m4
  --root_path ./datasets/m4
  --features M
  --enc_in 1
  --dec_in 1
  --c_out 1
  --d_model 768
  --is_gpt 1
  --pretrain 1
  --freeze 1
  --gpt2_path "${GPT2_PATH}"
  --loss SMAPE
  --optimizer adamw
  --weight_decay 0.001
  --grad_clip 1.0
  --lradj COS
  --tmax 10
  --eta_min 1e-8
  --batch_size 16
  --num_workers 10
  --train_epochs 100
  --itr 1
  --seed 42
  --split_len 2
  --w_l2s_flag 0
  --w_l2s_v 0.0001
  --revin_flag 0
  --multiscale_factors 1.0 0.5
  --ms_dynamic_edge_weight 1
  --ms_fusion_dropout 0.05
  --ms_extra_scale_init 0.005
  --gnn_residual_init 0.1
  --wandb_flag "${WANDB_FLAG}"
  --offline "${OFFLINE}"
  --wd_project "${WD_PROJECT}"
  --shared_results_path "${OTHERS_RESULTS_PATH}"
)

run_pattern() {
  local pattern="$1"
  shift
  echo "===== Running M4 ${pattern} ====="
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" run.py \
    "${COMMON_ARGS[@]}" \
    --seasonal_patterns "${pattern}" \
    "$@"
}

echo "GPT-2 source: ${GPT2_PATH}"

# Others is the M4 weighted aggregate of these three independently trained sets:
# Weekly: pred_len=13, seq_len=26
# Daily:  pred_len=14, seq_len=28
# Hourly: pred_len=48, seq_len=96
run_pattern Weekly \
  --d_ff 512 \
  --d_l_comp 336 \
  --layer_index "4*0_2*0_2" \
  --learning_rate 0.001 \
  --patience 15 \
  --patch_size_stride "2 2" \
  --out_dropout 0.1

run_pattern Daily \
  --d_ff 512 \
  --d_l_comp 336 \
  --layer_index "4*0_2*0_2" \
  --learning_rate 0.001 \
  --patience 15 \
  --patch_size_stride "4 4" \
  --out_dropout 0.1

run_pattern Hourly \
  --d_ff 128 \
  --d_l_comp 336 \
  --layer_index "4*0_2*0_2" \
  --learning_rate 0.001 \
  --patience 15 \
  --patch_size_stride "2 2" \
  --out_dropout 0.1

echo "===== Aggregating M4 Others ====="
"${PYTHON_BIN}" run.py \
  --aggregate_only 1 \
  --seasonal_patterns Others \
  --root_path ./datasets/m4 \
  --aggregate_results_path "${OTHERS_RESULTS_PATH}"

echo "Others forecasts and metrics directory: ${OTHERS_RESULTS_PATH}"
