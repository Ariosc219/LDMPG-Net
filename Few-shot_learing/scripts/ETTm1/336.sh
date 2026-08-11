#!/bin/bash
set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net

task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [[ "${task_root}" != "/" && ! -f "${task_root}/main.py" ]]; do
  task_root="$(dirname "${task_root}")"
done
path="$(cd "${1:-${task_root}}" && pwd)"
wd_project=""
gpu_id=${3:-0}

echo "$path"
echo "$wd_project"
cd "$path"

# Validation-selected 336 combination. Seed 48 keeps the comparison protocol
# fixed instead of selecting the best test-set seed from the replicate runs.
CUDA_VISIBLE_DEVICES=$gpu_id python main.py \
    --wd_project="$wd_project" \
    --run_name=final2_336 \
    --optimizer=adam \
    --weight_decay=0 \
    --grad_clip=0 \
    --batch_size=256 \
    --c_out=7 \
    --d_ff=512 \
    --d_l_comp=512 \
    --d_model=768 \
    --data=ETTm1 \
    --data_path=nan \
    --decay_fac=0.5 \
    --edge_eta_min=1e-08 \
    --enc_in=7 \
    --eta_min=1e-08 \
    --features=M \
    --fewshot_sampling=uniform_blocks \
    --fewshot_blocks=4 \
    --fewshot_budget_mode=current_windows \
    --scaler_scope=full_train \
    --freq=0 \
    --in_dropout=0 \
    --is_gpt=1 \
    --itr=1 \
    --label_len=48 \
    --layer_index="6*0_2*0_2" \
    --learning_rate=3e-5 \
    --lradj=COS \
    --model=LDMPG-Net \
    --multiscale_factors 1.0 0.75 0.5 \
    --ms_dynamic_edge_weight=0 \
    --ms_fusion_dropout=0.02 \
    --ms_extra_scale_init=0.005 \
    --multi=0 \
    --out_dropout=0.4 \
    --patch_size_stride="8 4" \
    --patience=8 \
    --percent=5 \
    --pred_len=336 \
    --revin_flag=1 \
    --root_path=nan \
    --seed=48 \
    --seq_len=256 \
    --split_len=2 \
    --sweep_flag=1 \
    --test_flag=0 \
    --tmax=80 \
    --train_epochs=80 \
    --train_shuffle_int=1 \
    --w_l2s_flag=1 \
    --w_l2s_v=1e-5 \
    --wandb_flag=1
