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
SHARED_RESULTS_PATH="${SHARED_RESULTS_PATH:-}"

ARGS=(
  --task_name short_term_forecast
  --is_training 1
  --model "${MODEL}"
  --data m4
  --root_path ./datasets/m4
  --features M
  --seasonal_patterns Quarterly
  --enc_in 1
  --dec_in 1
  --c_out 1
  --d_model 768
  --d_ff 336
  --d_l_comp 256
  --in_dropout 0
  --out_dropout 0.1
  --is_gpt 1
  --pretrain 1
  --freeze 1
  --gpt2_path "${GPT2_PATH}"
  --layer_index "6*0_2*0_2"
  --patch_size_stride "4 2"
  --split_len 2
  --loss SMAPE
  --optimizer adamw
  --learning_rate 0.0025
  --weight_decay 0.001
  --grad_clip 1.0
  --lradj COS
  --tmax 10
  --eta_min 1e-8
  --batch_size 16
  --num_workers 10
  --train_epochs 100
  --patience 10
  --itr 1
  --seed 42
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
)

if [[ -n "${SHARED_RESULTS_PATH}" ]]; then
  ARGS+=(--shared_results_path "${SHARED_RESULTS_PATH}")
fi

echo "===== Running M4 Quarterly (pred_len=8, seq_len=16) ====="
echo "GPT-2 source: ${GPT2_PATH}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" run.py "${ARGS[@]}"
