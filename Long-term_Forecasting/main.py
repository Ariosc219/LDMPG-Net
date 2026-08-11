import sys
sys.path.append('.')
from importlib import import_module

# import os
#os.environ['TRANSFORMERS_CACHE'] = '/code/huggingface/hub'
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from data_provider.data_factory import data_provider
from utils.tools import (
    EarlyStopping,
    adjust_learning_rate,
    visual,
    vali,
    test,
    load_content,
    model_forward,
)
from tqdm import tqdm
import numpy as np
import torch
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch.nn as nn
from torch import optim
import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import argparse
import random
import hashlib
import wandb
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
import shutil

from models.PatchTST import PatchTST
from models.GPT4TS import GPT4TS
from models.DLinear import DLinear
from models.FSCA import FSCA

LDMPG_Net = import_module('models.LDMPG-Net').LDMPG_Net
LDMPG_Net_HQ = import_module('models.LDMPG-Net_HQ').LDMPG_Net_HQ
globals()['LDMPG-Net'] = LDMPG_Net
globals()['LDMPG-Net_HQ'] = LDMPG_Net_HQ

# 设置PyTorch线程数（优化CPU利用率）
torch.set_num_threads(4)


class MSESmoothL1Loss(nn.Module):
    def __init__(self, mse_weight=0.8, smooth_l1_weight=0.2, beta=1.0):
        super().__init__()
        self.mse_weight = float(mse_weight)
        self.smooth_l1_weight = float(smooth_l1_weight)
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss(beta=float(beta))

    def forward(self, pred, target):
        return (
            self.mse_weight * self.mse(pred, target)
            + self.smooth_l1_weight * self.smooth_l1(pred, target)
        )


class TrainableModelEMA:
    """EMA for trainable parameters only, avoiding a second frozen GPT copy."""
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        one_minus_decay = 1.0 - self.decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    param.detach(), alpha=one_minus_decay
                )

    @torch.no_grad()
    def apply_shadow(self, model):
        if self.backup:
            raise RuntimeError('EMA shadow parameters are already applied.')
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])
        self.backup.clear()


def _parameter_lr_group(param_name):
    gate_markers = (
        'multiscale_embedding.scale_weight_logits',
        'gpt2.gnn_fine_gate',
        'gpt2.ms_residual_gates',
        'gpt2.ms_fusion_logits',
        'gpt2.ms_fusion_gate',
        'gpt2.ms_scale_embeddings',
        'ms_w_l2s',
    )
    gnn_markers = (
        'gpt2.gnn_layer',
        'gpt2.gnn_norm',
        'large_layer',
        'ms_l2s',
    )
    if any(marker in param_name for marker in gate_markers):
        return 'gate'
    if any(marker in param_name for marker in gnn_markers):
        return 'gnn'
    if param_name.startswith('gpt2.'):
        return 'pretrained'
    return 'head'


def build_optimizer_groups(trainable_params, args):
    lr_multipliers = {
        'pretrained': args.pretrained_lr_mult,
        'gnn': args.gnn_lr_mult,
        'gate': args.gate_lr_mult,
        'head': args.head_lr_mult,
    }
    buckets = {}
    assigned_param_ids = set()
    for param_name, param in trainable_params:
        param_id = id(param)
        if param_id in assigned_param_ids:
            raise RuntimeError(f'Duplicate trainable parameter encountered: {param_name}')
        assigned_param_ids.add(param_id)

        semantic_group = _parameter_lr_group(param_name)
        no_decay = (
            param.ndim <= 1
            or param_name.endswith('.bias')
            or 'wpe' in param_name
        )
        decay_group = 'no_decay' if no_decay else 'decay'
        bucket_key = (semantic_group, decay_group)
        buckets.setdefault(bucket_key, []).append(param)

    expected_param_ids = {id(param) for _, param in trainable_params}
    if assigned_param_ids != expected_param_ids:
        raise RuntimeError('Optimizer parameter grouping did not cover every trainable parameter exactly once.')

    optimizer_groups = []
    for semantic_group in ('pretrained', 'gnn', 'gate', 'head'):
        for decay_group in ('decay', 'no_decay'):
            params = buckets.get((semantic_group, decay_group), [])
            if not params:
                continue
            optimizer_groups.append({
                'params': params,
                'lr': args.learning_rate * lr_multipliers[semantic_group],
                'weight_decay': args.weight_decay if decay_group == 'decay' else 0.0,
                'group_name': f'{semantic_group}/{decay_group}',
            })
    return optimizer_groups


def build_stepwise_cosine_scheduler(optimizer, total_steps, eta_min, reference_lr):
    """Cosine decay per optimizer step while retaining LR ratios across groups."""
    total_steps = max(1, int(total_steps))
    min_factor = min(max(float(eta_min) / float(reference_lr), 0.0), 1.0)

    def cosine_factor(step):
        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        return min_factor + (1.0 - min_factor) * 0.5 * (
            1.0 + np.cos(np.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[cosine_factor for _ in optimizer.param_groups],
    )


def compact_tracking_name(value, max_length=128, hash_length=10):
    """Keep tracking names within service limits without losing uniqueness."""
    value = str(value)
    if len(value) <= max_length:
        return value
    digest = hashlib.sha1(value.encode('utf-8')).hexdigest()[:hash_length]
    prefix_length = max_length - hash_length - 1
    if prefix_length <= 0:
        raise ValueError('max_length must leave room for the hash suffix.')
    return f'{value[:prefix_length]}_{digest}'



###参数准备

def remove_directory_if_exists(path):
    """
        安全删除目录（如果存在）
        
        参数:
            path: 目录路径
    """
    
    if os.path.exists(path):
        shutil.rmtree(path)
        print(f"Dir '{path}' deleted。")
    else:
        print(f"Dir '{path}' does not exist.")



def randomize_weights_uniform(model, min_v=-1.0, max_v=1.0):
    """
    使用均匀分布随机初始化模型权重
    
    参数:
        model: 模型对象
        min_v: 最小值
        max_v: 最大值
    """
    for param in model.parameters():
        nn.init.uniform_(param, a=min_v, b=max_v) 



def randomize_weights_uniform_minmax(model):
    """
        根据权重范围随机初始化模型权重
        
        参数:
            model: 模型对象
    """
    for param in model.parameters():
        min_v = param.min().detach()    # 获取权重最小值
        max_v = param.max().detach()    # 获取权重最大值
        nn.init.uniform_(param, a=min_v, b=max_v)   # 在范围内均匀初始化


# 忽略警告信息（减少输出干扰）
warnings.filterwarnings('ignore')



# ===== 1. 命令行参数解析 =====
parser = argparse.ArgumentParser(description='GPT4TS')

# 检查点设置
parser.add_argument('--checkpoints', type=str, default='./checkpoints/')


# 数据集配置
parser.add_argument('--root_path', type=str, default='./dataset/traffic/')
parser.add_argument('--data_path', type=str, default='traffic.csv')
parser.add_argument(
    '--data',
    type=str,
    default='custom_traffic',
    choices=[
        'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2',
        'custom_traffic', 'custom_weather',
        'custom_electricity', 'custom_illness',
    ],
)
parser.add_argument(
    '--features',
    type=str,
    default='M',
    choices=['M', 'S'],
    help='M: multivariate-to-multivariate; S: univariate-to-univariate.',
)
parser.add_argument(
    '--freq',
    type=str,
    default='auto',
    help='Pandas frequency string. Use auto (or legacy value 0) to infer it from --data.',
)
parser.add_argument('--target', type=str, default='OT')
parser.add_argument('--embed', type=str, default='timeF')
parser.add_argument(
    '--percent',
    type=int,
    default=100,
    choices=[100],
    help='Long-term forecasting uses the complete official training split.',
)

parser.add_argument('--seq_len', type=int, default=512, choices=[512])
parser.add_argument('--pred_len', type=int, default=96, choices=[96, 192, 336, 720])
parser.add_argument('--label_len', type=int, default=48)

parser.add_argument('--decay_fac', type=float, default=0.75)
parser.add_argument('--learning_rate', type=float, default=0.0001)
parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'])
parser.add_argument('--weight_decay', type=float, default=1e-3)
parser.add_argument('--pretrained_lr_mult', type=float, default=1.0)
parser.add_argument('--gnn_lr_mult', type=float, default=1.0)
parser.add_argument('--gate_lr_mult', type=float, default=1.0)
parser.add_argument('--head_lr_mult', type=float, default=1.0)
parser.add_argument(
    '--grad_clip',
    type=float,
    default=1.0,
    help='Maximum gradient norm. Set to 0 to disable clipping.',
)
parser.add_argument('--batch_size', type=int, default=512)
parser.add_argument('--num_workers', type=int, default=10)
parser.add_argument('--train_epochs', type=int, default=10)
parser.add_argument('--lradj', type=str, default='COS')
parser.add_argument('--patience', type=int, default=3)

parser.add_argument('--is_gpt', type=int, default=1)
parser.add_argument('--e_layers', type=int, default=3)
parser.add_argument('--d_model', type=int, default=768)
parser.add_argument('--n_heads', type=int, default=16)
parser.add_argument('--d_ff', type=int, default=512)
parser.add_argument('--dropout', type=float, default=0.2)
parser.add_argument('--enc_in', type=int, default=862)
parser.add_argument('--c_out', type=int, default=862)
parser.add_argument('--kernel_size', type=int, default=25)

parser.add_argument(
    '--loss_func',
    type=str,
    default='mse',
    choices=['mse', 'mse_smoothl1', 'smape'],
)
parser.add_argument('--mse_loss_weight', type=float, default=0.8)
parser.add_argument('--smooth_l1_loss_weight', type=float, default=0.2)
parser.add_argument('--smooth_l1_beta', type=float, default=1.0)
parser.add_argument('--ema_decay', type=float, default=0.0,
                    help='EMA decay for trainable parameters; set to 0 to disable.')
parser.add_argument('--pretrain', type=int, default=1)
parser.add_argument('--freeze', type=int, default=1)
parser.add_argument(
    '--model',
    type=str,
    default='LDMPG-Net',
    choices=[
        'LDMPG-Net',
        'LDMPG-Net_HQ',
        'FSCA',
        'PatchTST',
        'GPT4TS',
        'DLinear',
    ],
)
parser.add_argument('--max_len', type=int, default=-1)
parser.add_argument('--hid_dim', type=int, default=16)
parser.add_argument('--tmax', type=int, default=10)

parser.add_argument('--patch_size_stride', type=str, default='48 48',
                    help='Two space-separated integers: patch size and stride.')

parser.add_argument('--itr', type=int, default=3)
parser.add_argument('--cos', type=int, default=0)

parser.add_argument('--is_llm', type=int, default=1) 
parser.add_argument('--llm_layers', type=int, default=6)

parser.add_argument('--fname', default='./checkpoints/', type=str, help='specify checkpoint run name')
parser.add_argument('--version_num', default='fsca', type=str)
parser.add_argument('--run_name', default='test', type=str)

parser.add_argument('--wd_project', default='time_llm_test', type=str)

parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--freeze_all', type=int, default=0)
parser.add_argument('--test_random', type=int, default=0)
parser.add_argument('--test_random_type', type=str, default='ori') 
parser.add_argument('--sweep_flag', type=int, default=0)
parser.add_argument('--test_flag', type=int, default=0)
parser.add_argument(
    '--run_test_after_train',
    type=int,
    default=1,
    choices=[0, 1],
    help='Run the official test split after training. Use 0 for validation-only searches.',
)
parser.add_argument('--wandb_flag', type=int, default=1)

parser.add_argument('--prompt_domain', type=int, default=1)

parser.add_argument('--in_dropout', type=float, default=0.2)
parser.add_argument('--out_dropout', type=float, default=0.2)

parser.add_argument('--hq_decoder_dim', type=int, default=128)
parser.add_argument('--hq_heads', type=int, default=4)
parser.add_argument('--hq_layers', type=int, default=2)
parser.add_argument('--hq_ff_dim', type=int, default=256)
parser.add_argument('--hq_dropout', type=float, default=0.1)
parser.add_argument(
    '--hq_time_dim',
    type=int,
    default=4,
    help='Dimension of batch_y_mark; ETTh1 with timeF and hourly data uses 4.',
)
parser.add_argument(
    '--hq_use_time_marks',
    type=int,
    default=1,
    choices=[0, 1],
    help='Add future calendar features to horizon queries.',
)
parser.add_argument(
    '--hq_prompt_gate_init',
    type=float,
    default=0.1,
    help='Initial sigmoid gate applied to the separately pooled prompt context.',
)

parser.add_argument('--fix_len', type=int, default=70)
parser.add_argument('--split_len', type=int, default=2)
parser.add_argument('--layer_index', type=str, default='4*0_2_4*0_2_4',
                    help='GPT layers*fine-GNN layers*coarse-GNN layers.')

parser.add_argument('--colon_token', type=int, default=25)
parser.add_argument('--num_statistics', type=int, default=4)
parser.add_argument('--len_statistics', type=int, default=5)

parser.add_argument('--lr_edge_weights', type=float, default=0.001) 
parser.add_argument('--eta_min', type=float, default=1e-8)
parser.add_argument('--edge_eta_min', type=float, default=1e-8) 
parser.add_argument('--revin_flag', type=int, default=0)

parser.add_argument('--test', type=int, default=0)

parser.add_argument('--multi', type=int, default=1)
parser.add_argument('--train_shuffle_int', type=int, default=1)
parser.add_argument(
    '--train_window_stride',
    type=int,
    default=1,
    help=(
        'Training-only rotating window stride. 1 keeps every sliding window; '
        'values greater than 1 sample one rotating offset per epoch.'
    ),
)

parser.add_argument(
    '--prompt_variant',
    type=str,
    default='legacy',
    choices=['legacy', 'horizon_distinct'],
    help=(
        'Prompt text used by LDMPG-Net. horizon_distinct restores a '
        'prediction-horizon task prompt and a distinct segment prompt.'
    ),
)

parser.add_argument('--w_l2s_flag', type=int, default=1)
parser.add_argument('--w_l2s_v', type=float, default=1)

parser.add_argument('--d_l_comp', type=int, default=336)

parser.add_argument('--multiscale_factors', type=float, nargs='+', default=[1.0, 0.5, 0.25],
                    help='Multi-scale factors for pyramid embedding (e.g., 1.0 0.5 0.25)')
parser.add_argument('--pyramid_fusion', type=int, default=1, choices=[0, 1])
parser.add_argument('--ms_dynamic_edge_weight', type=int, default=1, choices=[0, 1])
parser.add_argument('--ms_fusion_dropout', type=float, default=0.05)
parser.add_argument('--ms_extra_scale_init', type=float, default=0.005)
parser.add_argument('--ms_base_scale_weight', type=float, default=0.8)
parser.add_argument('--ms_extra_scale_decay', type=float, default=0.5)
parser.add_argument('--gnn_residual_init', type=float, default=0.1)
parser.add_argument(
    '--ms_unfreeze_gates',
    type=int,
    default=1,
    choices=[0, 1],
    help='Explicitly keep the four multi-scale gate/embedding parameter groups trainable when GPT is frozen.',
)

# 解析命令行参数
args = parser.parse_args()

if args.label_len <= 0 or args.label_len > args.seq_len:
    parser.error('--label_len must be in [1, seq_len].')
if args.batch_size <= 0:
    parser.error('--batch_size must be positive.')
if args.train_epochs <= 0:
    parser.error('--train_epochs must be positive.')
if args.train_window_stride <= 0:
    parser.error('--train_window_stride must be positive.')
if args.d_ff <= 0 or args.d_ff > args.d_model:
    parser.error('--d_ff must be positive and no larger than --d_model.')
if args.d_l_comp <= 0 or args.d_l_comp > args.d_model:
    parser.error('--d_l_comp must be positive and no larger than --d_model.')
if args.weight_decay < 0:
    parser.error('--weight_decay cannot be negative.')
if args.grad_clip < 0:
    parser.error('--grad_clip cannot be negative.')
if args.learning_rate <= 0:
    parser.error('--learning_rate must be positive.')
if args.eta_min < 0 or args.eta_min > args.learning_rate:
    parser.error('--eta_min must be in [0, learning_rate].')
if args.tmax <= 0:
    parser.error('--tmax must be positive.')
if any(multiplier <= 0 for multiplier in (
    args.pretrained_lr_mult,
    args.gnn_lr_mult,
    args.gate_lr_mult,
    args.head_lr_mult,
)):
    parser.error('All grouped learning-rate multipliers must be positive.')
if not 0 <= args.in_dropout < 1 or not 0 <= args.out_dropout < 1:
    parser.error('--in_dropout and --out_dropout must be in [0, 1).')
if args.hq_decoder_dim <= 0 or args.hq_ff_dim <= 0:
    parser.error('--hq_decoder_dim and --hq_ff_dim must be positive.')
if args.hq_heads <= 0 or args.hq_layers <= 0:
    parser.error('--hq_heads and --hq_layers must be positive.')
if args.hq_decoder_dim % args.hq_heads != 0:
    parser.error('--hq_decoder_dim must be divisible by --hq_heads.')
if args.hq_time_dim <= 0:
    parser.error('--hq_time_dim must be positive.')
if not 0 <= args.hq_dropout < 1:
    parser.error('--hq_dropout must be in [0, 1).')
if not 0.0 < args.hq_prompt_gate_init < 1.0:
    parser.error('--hq_prompt_gate_init must be in (0, 1).')
if not 0 <= args.ms_fusion_dropout < 1:
    parser.error('--ms_fusion_dropout must be in [0, 1).')
if not 0.0 < args.ms_base_scale_weight < 1.0:
    parser.error('--ms_base_scale_weight must be in (0, 1).')
if not 0.0 < args.ms_extra_scale_decay < 1.0:
    parser.error('--ms_extra_scale_decay must be in (0, 1).')
if not 0.0 <= args.ema_decay < 1.0:
    parser.error('--ema_decay must be in [0, 1).')
if args.smooth_l1_beta <= 0:
    parser.error('--smooth_l1_beta must be positive.')
if args.loss_func == 'mse_smoothl1':
    if args.mse_loss_weight < 0 or args.smooth_l1_loss_weight < 0:
        parser.error('Loss weights cannot be negative.')
    if not np.isclose(args.mse_loss_weight + args.smooth_l1_loss_weight, 1.0):
        parser.error('--mse_loss_weight and --smooth_l1_loss_weight must sum to 1.')
if any(factor <= 0 or factor > 1 for factor in args.multiscale_factors):
    parser.error('--multiscale_factors values must be in (0, 1].')
if not np.isclose(args.multiscale_factors[0], 1.0):
    parser.error('The first --multiscale_factors value must be the base scale 1.0.')
if any(
    left <= right
    for left, right in zip(args.multiscale_factors, args.multiscale_factors[1:])
):
    parser.error('--multiscale_factors must be unique and strictly decreasing.')
if args.model in {'LDMPG-Net', 'LDMPG-Net_HQ'} and (
    not args.is_gpt or not args.pretrain
):
    parser.error(
        '{} currently requires --is_gpt=1 and --pretrain=1.'.format(args.model)
    )

# 布尔参数转换
args.train_shuffle = bool(args.train_shuffle_int)   # 将整数标志转换为布尔值

# 处理单变量情况
if not args.multi:
    args.enc_in = 1   # 单变量时特征维度为1    


# ===== 2. 图神经网络层配置解析 =====
parts = args.layer_index.split('*')    # 按*分割字符串
if len(parts) > 3:
    parser.error('--layer_index must have at most three "*" separated fields.')

# 提取GPT层数
args.gpt_layers = int(parts[0]) if parts[0] else None   # 第一部分为GPT层数
if args.gpt_layers is None or args.gpt_layers <= 0:
    parser.error('The first --layer_index field (GPT layer count) must be positive.')

# 提取GNN层索引
if len(parts) > 1 and parts[1]:
    # 将第二部分按_分割为整数列表
    args.gnn_layer_index = [int(x) for x in parts[1].split('_')]
    # 生成字符串表示（用于日志）
    args.gnn_layer_index_str = '_'.join(str(x) for x in args.gnn_layer_index)
else:
    args.gnn_layer_index = []
    args.gnn_layer_index_str = ""

# 提取大尺度GNN层索引
if len(parts) > 2 and parts[2]:
    args.l_gnn_layer_index = [int(x) for x in parts[2].split('_')]
    args.l_gnn_layer_index_str = '_'.join(str(x) for x in args.l_gnn_layer_index)
else:
    args.l_gnn_layer_index = []
    args.l_gnn_layer_index_str = ""

# 解析分块参数
try:
    args.patch_size, args.stride = [int(x) for x in args.patch_size_stride.split()]
except ValueError:
    parser.error('--patch_size_stride must contain exactly two integers, e.g. "48 48".')
if args.patch_size <= 0 or args.patch_size > args.seq_len or args.stride <= 0:
    parser.error('Patch size must be in [1, seq_len] and stride must be positive.')
patch_num = (args.seq_len - args.patch_size) // args.stride + 2
if args.split_len <= 0 or args.split_len > patch_num:
    parser.error('--split_len must be positive and no larger than the number of patches.')
all_gnn_layers = args.gnn_layer_index + args.l_gnn_layer_index
if any(layer < 0 or layer > args.gpt_layers for layer in all_gnn_layers):
    parser.error('GNN layer indices must be between 0 and gpt_layers (inclusive).')

# print(args.gpt_layers)
# print(args.gnn_layer_index)
# print(args.l_gnn_layer_index)


# ===== 3. 数据集路径配置 =====
if args.sweep_flag == 1:     # 超参数扫描模式下自动配置数据集路径
    if args.data == 'ETTh1':
        args.root_path = './datasets/ETT-small/'
        args.data_path = 'ETTh1.csv'
    elif args.data == 'ETTh2':
        args.root_path = './datasets/ETT-small/'
        args.data_path = 'ETTh2.csv'
    elif args.data == 'ETTm1':
        args.root_path = './datasets/ETT-small/'
        args.data_path = 'ETTm1.csv'
    elif args.data == 'ETTm2':
        args.root_path = './datasets/ETT-small/'
        args.data_path = 'ETTm2.csv'
    elif args.data == 'custom_traffic':
        args.root_path = './datasets/traffic/'
        args.data_path = 'traffic.csv'
    elif args.data == 'custom_weather':
        args.root_path = './datasets/weather/'
        args.data_path = 'weather.csv'
    elif args.data == 'custom_electricity':
        args.root_path = './datasets/electricity/'
        args.data_path = 'electricity.csv'
    elif args.data == 'custom_illness':
        args.root_path = './datasets/illness/'
        args.data_path = 'national_illness.csv'
else:
    pass

AUTO_FREQUENCIES = {
    'ETTh1': '1h',
    'ETTh2': '1h',
    'ETTm1': '15min',
    'ETTm2': '15min',
    'custom_traffic': '1h',
    'custom_weather': '10min',
    'custom_electricity': '1h',
    'custom_illness': '1W',
}
if args.freq.lower() in {'0', 'auto'}:
    args.freq = AUTO_FREQUENCIES[args.data]

# 提取数据名称（不含扩展名）
args.data_name = args.data_path.split('.')[0]


# ===== 4. 设置随机种子（确保实验可复现） =====
fix_seed = args.seed
random.seed(fix_seed)       # Python随机模块
torch.manual_seed(fix_seed) # PyTorch随机种子
np.random.seed(fix_seed)    # NumPy随机种子
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(fix_seed)

# 季节性映射（用于频率解析）
SEASONALITY_MAP = {
   "minutely": 1440,
   "10_minutes": 144,
   "half_hourly": 48,
   "hourly": 24,
   "daily": 7,
   "weekly": 1,
   "monthly": 12,
   "quarterly": 4,
   "yearly": 1
}


# 存储多次实验结果的列表
mses = []   # 存储MSE结果
maes = []   # 存储MAE结果


# ===== 5. 主实验循环（多次独立实验） =====
args.train_shuffle_int = 1 if args.train_shuffle else 0

for ii in range(args.itr):  # 运行指定次数的独立实验
    
    # 生成实验组名称（包含所有关键参数）
    scale_tag = '-'.join('{:g}'.format(factor) for factor in args.multiscale_factors)
    group_name = (
        f'{args.model}_ps{args.patch_size}_{args.stride}'
        f'_sl{args.seq_len}_df{args.d_ff}'
        f'_gl{args.gpt_layers}_{args.gnn_layer_index_str}'
        f'*{args.l_gnn_layer_index_str}_spl{args.split_len}'
        f'_ms{scale_tag}_b{args.batch_size}'
        f'_opt{args.optimizer}_lr{args.learning_rate}'
        f'_wd{args.weight_decay}_gc{args.grad_clip}'
        f'_sch{args.lradj}_loss{args.loss_func}'
        f'_ema{args.ema_decay}'
        f'_tws{args.train_window_stride}_pr{args.prompt_variant}'
        f'_dl{args.d_l_comp}_s{args.seed}'
    )
    if args.model == 'LDMPG-Net_HQ':
        group_name += (
            f'_hq{args.hq_decoder_dim}h{args.hq_heads}'
            f'l{args.hq_layers}f{args.hq_ff_dim}'
            f't{args.hq_time_dim}m{args.hq_use_time_marks}'
            f'pg{args.hq_prompt_gate_init:g}'
        )
    
    # 实验设置名称     
    setting = 'v{}_r{}_nh{}_dn{}_pl{}'.format(
        args.version_num,   # 实验版本
        args.run_name,      # 运行名称
        args.n_heads,       # 注意力头数
        args.data_name,     # 数据集名称
        args.pred_len,      # 预测长度
        )
    
    # 创建唯一实验ID（时间戳+随机字符串）
    import datetime
    import uuid
    current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    random_string = uuid.uuid4().hex[:6]


    # Linux limits each individual path component to 255 bytes. The complete
    # parameter-rich experiment name can exceed that limit even though the
    # overall path is valid, so retain a readable prefix plus a stable hash.
    full_output_name = f'{group_name}_{setting}'
    filesystem_output_name = compact_tracking_name(
        full_output_name,
        max_length=160,
        hash_length=12,
    )
    if filesystem_output_name != full_output_name:
        print(
            'Checkpoint directory name shortened from {} to {} characters: {}'.format(
                len(full_output_name),
                len(filesystem_output_name),
                filesystem_output_name,
            )
        )

    # 构建输出目录结构
    args.it_fname = os.path.join(
        args.fname,
        args.wd_project,
        filesystem_output_name,
        f'seed-{args.seed}-itr-{ii}',
        f'{current_time}_{random_string}',
    )
    args.log_path = os.path.join(args.it_fname, 'log')  # 日志目录
    args.pth_path = os.path.join(args.it_fname, 'pth')  # 模型保存目录

    # folder_path = args.it_fname

    # 创建目录（确保存在）
    os.makedirs(args.log_path, exist_ok=True)
    os.makedirs(args.pth_path, exist_ok=True)

    # print(f'save_path: {args.log_path}')



# ===== 6. W&B（Weights & Biases）初始化 =====
    wandb_group_name = compact_tracking_name(group_name, max_length=128)
    wandb_run_name = compact_tracking_name(
        f'{setting}_seed{args.seed}_it{ii}',
        max_length=128,
    )
    args.wandb_group_name = wandb_group_name
    args.wandb_group_name_full = group_name
    if wandb_group_name != group_name:
        print(
            'W&B group name shortened from {} to {} characters: {}'.format(
                len(group_name), len(wandb_group_name), wandb_group_name
            )
        )

    if args.wandb_flag:
        # 初始化W&B运行
        run = wandb.init(
            # Set the project where this run will be logged
            project=f"{args.wd_project}", 
            # We pass a run name (otherwise it’ll be randomly assigned, like sunshine-lollypop-10)
            name=wandb_run_name,
            group=wandb_group_name,
            config=args) 
    else:
        run = wandb.init(mode="disabled")

# ===== 7. 数据加载 =====
# 加载训练集
    train_data, train_loader = data_provider(args, 'train', train_shuffle=args.train_shuffle)
# 加载验证集    
    vali_data, vali_loader = data_provider(args, 'val')
# 加载测试集
    if args.run_test_after_train:
        test_data, test_loader = data_provider(args, 'test')
    else:
        test_data, test_loader = None, None

    expected_enc_in = train_data.enc_in if args.multi else 1
    if args.enc_in != expected_enc_in:
        print(
            'Adjusting enc_in from {} to {} to match the loaded {} data.'.format(
                args.enc_in, expected_enc_in, args.data
            )
        )
        args.enc_in = expected_enc_in
    args.c_out = expected_enc_in
    print('data frequency = {}'.format(args.freq))
        
# 设备设置（优先使用GPU）
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print('CUDA not available - running on CPU.')
# 计时和步数计算
    time_now = time.time()  # 当前时间（用于计时）
    train_steps = len(train_loader) # 训练步数（批次数量）
    if train_steps == 0:
        raise RuntimeError(
            'The training loader is empty. Reduce --batch_size or check the dataset path.'
        )

   
   
# ===== 8. 模型初始化 =====   
    model_class = globals()[args.model] # 从全局命名空间获取模型类
# 实例化模型（传递参数和设备信息）
    model = model_class(args, device).to(device)   # 调用模型构造函数


# 设置优化器
    trainable_params = [
        (name, param) for name, param in model.named_parameters()
        if param.requires_grad
    ]
    optimizer_groups = build_optimizer_groups(trainable_params, args)
    optimizer_class = torch.optim.Adam if args.optimizer == 'adam' else torch.optim.AdamW
    model_optim = optimizer_class(
        optimizer_groups,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    print(
        '{} trainable parameters: {:,}; weight_decay={}'.format(
            args.optimizer,
            sum(param.numel() for _, param in trainable_params),
            args.weight_decay,
        )
    )
    for param_group in model_optim.param_groups:
        print(
            '  optimizer group {:>20}: lr={:.8g}, weight_decay={}, parameters={:,}'.format(
                param_group['group_name'],
                param_group['lr'],
                param_group['weight_decay'],
                sum(param.numel() for param in param_group['params']),
            )
        )
    model_ema = TrainableModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    if model_ema is not None:
        print(
            'EMA enabled: decay={}, tracked trainable tensors={}'.format(
                args.ema_decay, len(model_ema.shadow)
            )
        )

# 初始化早停机制
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    
    # 损失函数选择
    if args.loss_func == 'mse':
        criterion = nn.MSELoss()
    elif args.loss_func == 'mse_smoothl1':
        criterion = MSESmoothL1Loss(
            mse_weight=args.mse_loss_weight,
            smooth_l1_weight=args.smooth_l1_loss_weight,
            beta=args.smooth_l1_beta,
        )
    elif args.loss_func == 'smape':

        # 自定义SMAPE损失
        class SMAPE(nn.Module):
            def __init__(self):
                super(SMAPE, self).__init__()
            def forward(self, pred, true):
                return torch.mean(200 * torch.abs(pred - true) / (torch.abs(pred) + torch.abs(true) + 1e-8))
        criterion = SMAPE()
    # Model selection remains aligned with the reported long-term forecasting MSE.
    eval_criterion = nn.MSELoss()
    
    # 学习率调度器配置
    if args.lradj == 'COS':     # Cosine退火调度器
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            model_optim, T_max=args.tmax, eta_min=args.eta_min
        )
    elif args.lradj == 'COS_STEP':
        scheduler = build_stepwise_cosine_scheduler(
            model_optim,
            total_steps=args.tmax * train_steps,
            eta_min=args.eta_min,
            reference_lr=args.learning_rate,
        )
    elif args.lradj == 'TST':       # OneCycle学习率策略
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=args.pct_start,
                                            epochs=args.train_epochs,
                                            max_lr=[
                                                group['lr'] for group in model_optim.param_groups
                                            ])




# ===== 9. 训练循环 =====
    best_val_loss_seen = float('inf')
    best_val_mae_at_best_mse = float('nan')
    for epoch in range(args.train_epochs):


        model.train()

        iter_count = 0      # 迭代计数器
        train_loss = []     # 存储训练损失
        epoch_time = time.time()    # 当前epoch开始时间



        # 遍历训练批次
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):
            # batch_x: [512, 512, 862] 历史序列
            # batch_y: [512, 96, 862] 未来序列
            # 测试模式下只处理前4个批次
            if args.test_flag == 1:
                if i > 3:
                    break

            iter_count += 1
            # 梯度清零 防止积累
            model_optim.zero_grad()
            # 数据迁移到GPU =====iu
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            # 前向传播 调用pytorch自带的forward方法
            outputs = model_forward(
                model,
                batch_x,
                ii,
                batch_x_mark=batch_x_mark,
                batch_y_mark=batch_y_mark,
            )

            # 计算损失 =====(与评价指标的关联 也可以作为要点描写)
            outputs = outputs[:, -args.pred_len:, :]# 取预测部分
            batch_y = batch_y[:, -args.pred_len:, :].to(device)# 对应真实值
            loss = criterion(outputs, batch_y)# 计算损失函数值
            # 记录损失 =====
            train_loss.append(loss.item())

            # wandb.log({'Train Loss iter': loss.item()})
            #每100批次打印训练信息

            if (i + 1) % 100 == 0:
                print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                #计算速度和剩余时间
                speed = (time.time() - time_now) / iter_count
                left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                #充值计数器
                iter_count = 0
                time_now = time.time()
            # 反向传播 =====
            loss.backward()# 自动计算梯度
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    (param for _, param in trainable_params),
                    max_norm=args.grad_clip,
                )
            # 参数更新 =====
            model_optim.step()# 更新模型参数
            if model_ema is not None:
                model_ema.update(model)
            if args.lradj in {'TST', 'COS_STEP'}:
                scheduler.step()

        #记录epoch信息
        log = "Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time)
        print(log)
        with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
            f.write(log)
            f.write('\n')

        # wandb.log({'train cost per epoch': time.time() - epoch_time, "epoch": epoch})



# ===== 10. 验证集评估 =====
        train_loss = np.average(train_loss) # 平均训练损失
        if model_ema is not None:
            model_ema.apply_shadow(model)
        vali_loss, vali_mae = vali(
            model, vali_data, vali_loader, eval_criterion, args, device, ii
        )
            
        log = (
            "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} "
            "Vali MSE/Loss: {3:.7f} Vali MAE: {4:.7f}"
        ).format(epoch + 1, train_steps, train_loss, vali_loss, vali_mae)
        if vali_loss < best_val_loss_seen:
            best_val_loss_seen = float(vali_loss)
            best_val_mae_at_best_mse = float(vali_mae)
        print(log)
        with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
            f.write(log)
            f.write('\n')

        if args.wandb_flag:
            lr_metrics = {
                'lr/{}'.format(group['group_name']): group['lr']
                for group in model_optim.param_groups
            }
            tracking_model = model.module if hasattr(model, 'module') else model
            architecture_metrics = {}
            if hasattr(tracking_model, 'horizon_decoder'):
                architecture_metrics['hq/prompt_gate'] = float(
                    tracking_model.horizon_decoder.prompt_gate.detach().cpu()
                )
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': vali_loss,
                'val_mae': vali_mae,
                'best_val_loss': best_val_loss_seen,
                'best_val_mae_at_best_mse': best_val_mae_at_best_mse,
                'lr': model_optim.param_groups[0]['lr'],
                **lr_metrics,
                **architecture_metrics,
            })


        # 更新学习率
        if args.lradj == 'COS':
            scheduler.step()    # 调用学习率调度器
            log = "lr = {:.10f}".format(model_optim.param_groups[0]['lr'])
            # print(log)
            with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
                f.write(log)
                f.write('\n')
            # wandb.log({'lr': model_optim.param_groups[0]['lr'], "epoch": epoch})
        elif args.lradj in {'TST', 'COS_STEP'}:
            log = "lr = {:.10f}".format(model_optim.param_groups[0]['lr'])
            with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
                f.write(log)
                f.write('\n')
        else:
            # 自定义学习率调整
            adjust_learning_rate(model_optim, epoch + 1, args)
            
        # 早停检查   
        early_stopping(vali_loss, model, args.pth_path)
        if model_ema is not None:
            model_ema.restore(model)
        if early_stopping.early_stop:
            print("Early stopping")
            with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
                f.write("Early stopping")
                f.write('\n')
            break


# ===== 11. 测试集评估 =====
    # 加载最佳模型（早停时保存的）
    if args.run_test_after_train:
        best_model_path = args.pth_path + '/' + 'checkpoint.pth'
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print("------------------------------------")

        mse, mae = test(model, test_data, test_loader, args, device, ii)
        mses.append(mse)
        maes.append(mae)

        log = "Test metrics | MSE: {:.8f}, MAE: {:.8f}".format(mse, mae)
        print(log)
        with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
            f.write(log)
            f.write('\n')

        if args.wandb_flag:
            # Keep the legacy names for existing dashboards and add explicit
            # test-prefixed names so validation and test metrics cannot be mixed.
            wandb.log({
                'test_mse': mse,
                'test_mae': mae,
                'mse': mse,
                'mae': mae,
                'epoch': epoch,
            })
            run.summary['test_mse'] = mse
            run.summary['test_mae'] = mae
    else:
        print(
            'Validation-only run: skipped the official test split. '
            'Best validation MSE={:.7f}, MAE@best-MSE={:.7f}'.format(
                best_val_loss_seen, best_val_mae_at_best_mse
            )
        )
        if args.wandb_flag:
            run.summary['best_val_loss'] = best_val_loss_seen
            run.summary['best_val_mae_at_best_mse'] = best_val_mae_at_best_mse
    run.finish()

if mses:
    print(
        'Final test over {} run(s): MSE {:.6f} +/- {:.6f}, MAE {:.6f} +/- {:.6f}'.format(
            len(mses), np.mean(mses), np.std(mses), np.mean(maes), np.std(maes)
        )
    )
else:
    print('Completed validation-only run(s); no test metrics were computed.')
