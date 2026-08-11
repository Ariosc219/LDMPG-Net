#!/bin/bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [[ "${task_root}" != "/" && ! -f "${task_root}/main.py" ]]; do
  task_root="$(dirname "${task_root}")"
done
path="$(cd "${1:-${task_root}}" && pwd)"
wd_project=""
gpu_id=$3

echo $path
echo $wd_project
cd "$path"

CUDA_VISIBLE_DEVICES=$gpu_id python main.py \
    --wd_project="$wd_project" \
    --batch_size=64 \
    --c_out=21 \
    --d_ff=512 \
    --d_l_comp=512 \
    --d_model=768 \
    --data=custom_weather \
    --data_path=nan \
    --decay_fac=0.5 \
    --edge_eta_min=1e-08 \
    --enc_in=21 \
    --eta_min=1e-08 \
    --features=M \
    --freq=10min \
    --in_dropout=0.2 \
    --is_gpt=1 \
    --pretrain=1 \
    --freeze=1 \
    --itr=1 \
    --label_len=48 \
    --layer_index=4*0_4*0_4 \
    --learning_rate=0.0003 \
    --optimizer=adamw \
    --weight_decay=0.001 \
    --grad_clip=1.0 \
    --lradj=COS_STEP \
    --model=LDMPG-Net \
    --multiscale_factors 1.0 0.5 0.25 \
    --pyramid_fusion=1 \
    --ms_dynamic_edge_weight=0 \
    --ms_fusion_dropout=0.05 \
    --ms_extra_scale_init=0.005 \
    --gnn_residual_init=0.1 \
    --multi=1 \
    --out_dropout=0.1 \
    --patch_size_stride="48 48" \
    --patience=12 \
    --percent=100 \
    --pred_len=96 \
    --revin_flag=0 \
    --root_path=nan \
    --run_name=long_multiscale \
    --seed=42 \
    --seq_len=512 \
    --split_len=2 \
    --sweep_flag=1 \
    --test_flag=0 \
    --tmax=50 \
    --train_epochs=50 \
    --train_shuffle_int=1 \
    --train_window_stride=4 \
    --w_l2s_flag=1 \
    --w_l2s_v=0.0001 \
    --wandb_flag=1
