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
    --c_out=7 \
    --d_ff=256 \
    --d_l_comp=256 \
    --d_model=768 \
    --data=ETTm2 \
    --data_path=nan \
    --decay_fac=0.75 \
    --edge_eta_min=1e-08 \
    --enc_in=7 \
    --eta_min=0.000001 \
    --features=M \
    --freq=15min \
    --in_dropout=0.01 \
    --is_gpt=1 \
    --pretrain=1 \
    --freeze=1 \
    --itr=1 \
    --label_len=48 \
    --layer_index=4*0_2_4*1_3 \
    --learning_rate=0.00003 \
    --pretrained_lr_mult=0.1 \
    --gnn_lr_mult=0.5 \
    --gate_lr_mult=0.25 \
    --head_lr_mult=1.0 \
    --optimizer=adamw \
    --weight_decay=0.001 \
    --grad_clip=1.0 \
    --lradj=COS_STEP \
    --loss_func=mse_smoothl1 \
    --mse_loss_weight=0.8 \
    --smooth_l1_loss_weight=0.2 \
    --smooth_l1_beta=1.0 \
    --ema_decay=0 \
    --model=LDMPG-Net \
    --multiscale_factors 1.0 0.5 0.25 \
    --ms_base_scale_weight=0.8 \
    --ms_extra_scale_decay=0.5 \
    --pyramid_fusion=1 \
    --ms_dynamic_edge_weight=0 \
    --ms_fusion_dropout=0.05 \
    --ms_extra_scale_init=0.005 \
    --gnn_residual_init=0.1 \
    --ms_unfreeze_gates=1 \
    --multi=1 \
    --out_dropout=0.2 \
    --patch_size_stride="32 32" \
    --patience=15 \
    --percent=100 \
    --pred_len=192 \
    --revin_flag=1 \
    --root_path=nan \
    --prompt_variant=legacy \
    --run_name=ettm2_inferred_h2_sparse_s42_pl192 \
    --run_test_after_train=1 \
    --seed=42 \
    --seq_len=512 \
    --split_len=2 \
    --sweep_flag=1 \
    --test_flag=0 \
    --tmax=782 \
    --train_epochs=782 \
    --train_shuffle_int=1 \
    --train_window_stride=16 \
    --w_l2s_flag=1 \
    --w_l2s_v=0.0001 \
    --wandb_flag=1
