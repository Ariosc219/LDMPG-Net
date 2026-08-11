import sys
sys.path.append('.')
from importlib import import_module

# import os
#os.environ['TRANSFORMERS_CACHE'] = '/code/huggingface/hub'
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual, vali, test, load_content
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
import wandb
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
import shutil

from models.PatchTST import PatchTST
from models.GPT4TS import GPT4TS
from models.DLinear import DLinear
from models.FSCA import FSCA

LDMPG_Net = import_module('models.LDMPG-Net').LDMPG_Net
globals()['LDMPG-Net'] = LDMPG_Net

# 设置PyTorch线程数（优化CPU利用率）
torch.set_num_threads(4)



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
parser.add_argument('--data', type=str, default='custom')
parser.add_argument('--features', type=str, default='M')
parser.add_argument('--freq', type=int, default=1)
parser.add_argument('--target', type=str, default='OT')
parser.add_argument('--embed', type=str, default='timeF')
parser.add_argument('--percent', type=int, default=10)
parser.add_argument('--fewshot_sampling', type=str, default='uniform_blocks',
                    choices=['head', 'uniform_blocks'],
                    help='Training-window selection for percent < 100.')
parser.add_argument('--fewshot_blocks', type=int, default=4,
                    help='Number of uniformly spaced contiguous training-window blocks.')
parser.add_argument('--fewshot_budget_mode', type=str, default='current_windows',
                    choices=['current_windows', 'exact_windows'],
                    help='Preserve legacy sample count or use an exact percentage of valid windows.')
parser.add_argument('--scaler_scope', type=str, default='full_train',
                    choices=['full_train'],
                    help='Fit StandardScaler on the complete official training split.')

parser.add_argument('--seq_len', type=int, default=512)
parser.add_argument('--pred_len', type=int, default=96)
parser.add_argument('--label_len', type=int, default=48)

parser.add_argument('--decay_fac', type=float, default=0.75)
parser.add_argument('--learning_rate', type=float, default=0.0001)
parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'],
                    help='Optimizer used for training. adam reproduces the historical FSCA setting.')
parser.add_argument('--weight_decay', type=float, default=1e-3)
parser.add_argument('--grad_clip', type=float, default=1.0)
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

parser.add_argument('--loss_func', type=str, default='mse')
parser.add_argument('--pretrain', type=int, default=1)
parser.add_argument('--freeze', type=int, default=1)
parser.add_argument('--model', type=str, default='LDMPG-Net')
parser.add_argument('--max_len', type=int, default=-1)
parser.add_argument('--hid_dim', type=int, default=16)
parser.add_argument('--tmax', type=int, default=10)

parser.add_argument('--patch_size_stride', type=str, help='A space-separated string of integers')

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
parser.add_argument('--wandb_flag', type=int, default=1)

parser.add_argument('--prompt_domain', type=int, default=1)

parser.add_argument('--in_dropout', type=float, default=0.2)
parser.add_argument('--out_dropout', type=float, default=0.2)

parser.add_argument('--fix_len', type=int, default=70)
parser.add_argument('--split_len', type=int, default=2)
parser.add_argument('--layer_index', type=str, help='A space-separated string of integers')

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

parser.add_argument('--w_l2s_flag', type=int, default=1)
parser.add_argument('--w_l2s_v', type=float, default=1)

parser.add_argument('--d_l_comp', type=int, default=336)

parser.add_argument('--multiscale_factors', type=float, nargs='+', default=[1.0, 0.5, 0.25],
                    help='Multi-scale factors for pyramid embedding (e.g., 1.0 0.5 0.25)')
parser.add_argument('--pyramid_fusion', type=int, default=1)
parser.add_argument('--ms_dynamic_edge_weight', type=int, default=1)
parser.add_argument('--ms_fusion_dropout', type=float, default=0.05)
parser.add_argument('--ms_extra_scale_init', type=float, default=0.005)
parser.add_argument('--gnn_residual_init', type=float, default=0.1)

# 解析命令行参数
args = parser.parse_args()

# 布尔参数转换
args.train_shuffle = bool(args.train_shuffle_int)   # 将整数标志转换为布尔值

# 处理单变量情况
if not args.multi:
    args.enc_in = 1   # 单变量时特征维度为1    


# ===== 2. 图神经网络层配置解析 =====
parts = args.layer_index.split('*')    # 按*分割字符串

# 提取GPT层数
args.gpt_layers = int(parts[0]) if parts[0] else None   # 第一部分为GPT层数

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
args.patch_size, args.stride = [int(x) for x in args.patch_size_stride.split()] # 分割为整数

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


# 提取数据名称（不含扩展名）
args.data_name = args.data_path.split('.')[0]


# ===== 4. 设置随机种子（确保实验可复现） =====
fix_seed = args.seed
random.seed(fix_seed)       # Python随机模块
torch.manual_seed(fix_seed) # PyTorch随机种子
np.random.seed(fix_seed)    # NumPy随机种子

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
    group_name = '{}_ps{}_{}_sl{}_df{}_gl{}_{}*{}_b{}_l{}_em{}_rf{}_e{}_mul{}_ts{}_wf{}_wv{}_id{}_od{}_dl{}_s{}{}'.format(
        # ... 参数拼接生成唯一组名 ...
        args.model, 
        args.patch_size,
        args.stride,
        args.seq_len,
        args.d_ff,

        args.gpt_layers,
        args.gnn_layer_index_str,
        args.l_gnn_layer_index_str,
        #args.split_len,
        args.batch_size,

        args.learning_rate,
        args.eta_min,
        args.revin_flag,
        args.train_epochs,
        args.multi,

        args.train_shuffle_int,
        args.w_l2s_flag,
        args.w_l2s_v,
        args.in_dropout,
        args.out_dropout,

        args.d_l_comp,

        args.seed,
        args.patience,
        )
    
    # 实验设置名称     
    # setting = 'v{}_r{}_nh{}_dn{}_pl{}'.format(
    #     args.version_num,   # 实验版本
    #     args.run_name,      # 运行名称
    #     args.n_heads,       # 注意力头数
    #     args.data_name,     # 数据集名称
    #     args.pred_len,      # 预测长度
    #     )
    setting = 'v{}_nh{}_dn{}_pl{}'.format(
        args.version_num,   # 实验版本
        #args.run_name,      # 运行名称
        args.n_heads,       # 注意力头数
        args.data_name,     # 数据集名称
        args.pred_len,      # 预测长度
        )
    
    # 创建唯一实验ID（时间戳+随机字符串）
    import datetime
    import uuid
    current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    random_string = uuid.uuid4().hex[:6]


    # 构建输出目录结构
    args.it_fname = os.path.join(args.fname, args.wd_project, group_name + '_' + setting, f'seed-{args.seed}' + f'-itr-{ii}', f'{current_time}_{random_string}')
    args.log_path = os.path.join(args.it_fname, 'log')  # 日志目录
    args.pth_path = os.path.join(args.it_fname, 'pth')  # 模型保存目录

    # folder_path = args.it_fname

    # 创建目录（确保存在）
    os.makedirs(args.log_path, exist_ok=True)
    os.makedirs(args.pth_path, exist_ok=True)

    # print(f'save_path: {args.log_path}')



# ===== 6. W&B（Weights & Biases）初始化 =====
    wandb_group_name = f'{group_name}'  # W&B组名
    wandb_run_name = f'{args.run_name}_{setting}_seed{args.seed}_it{ii}'    # W&B运行名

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

    if args.freq == 0:
        args.freq = 'h'




# ===== 7. 数据加载 =====
# 加载训练集
    train_data, train_loader = data_provider(args, 'train', train_shuffle=args.train_shuffle)
# 加载验证集    
    vali_data, vali_loader = data_provider(args, 'val')
# 加载测试集
    test_data, test_loader = data_provider(args, 'test')

# 设置季节性频率（如果不是小时数据）
    if args.freq != 'h':
        args.freq = SEASONALITY_MAP[test_data.freq]
        print("freq = {}".format(args.freq))
        
# 设备设置（优先使用GPU）
    device = torch.device('cuda:0')
# 计时和步数计算
    time_now = time.time()  # 当前时间（用于计时）
    train_steps = len(train_loader) # 训练步数（批次数量）

   
   
# ===== 8. 模型初始化 =====   
    model_class = globals()[args.model] # 从全局命名空间获取模型类
# 实例化模型（传递参数和设备信息）
    model = model_class(args, device)   # 调用模型构造函数


# 设置优化器（Adam优化器）
    # Historical ETTm1-336 runs used Adam; priority 2 changed this to grouped
    # AdamW. Expose both so optimizer comparisons keep every other setting fixed.
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if args.optimizer == 'adam':
        model_optim = torch.optim.Adam(
            trainable_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        trainable_param_count = sum(param.numel() for param in trainable_params)
        print(
            'Adam trainable parameters: total={} weight_decay={}'.format(
                trainable_param_count,
                args.weight_decay,
            )
        )
    else:
        decay_params = []
        no_decay_params = []
        for param_name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if param.ndim <= 1 or param_name.endswith('.bias') or 'wpe' in param_name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_groups = [
            {
                'name': 'decay',
                'params': decay_params,
                'weight_decay': args.weight_decay,
            },
            {
                'name': 'no_decay',
                'params': no_decay_params,
                'weight_decay': 0.0,
            },
        ]
        model_optim = torch.optim.AdamW(
            optimizer_groups,
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        decay_param_count = sum(param.numel() for param in decay_params)
        no_decay_param_count = sum(param.numel() for param in no_decay_params)
        print(
            'AdamW trainable parameters: decay={} no_decay={} weight_decay={}'.format(
                decay_param_count,
                no_decay_param_count,
                args.weight_decay,
            )
        )

# 初始化早停机制
    early_stopping = EarlyStopping(
        patience=args.patience,
        verbose=True,
    )
    
    # 损失函数选择
    if args.loss_func == 'mse':
        criterion = nn.MSELoss()
    elif args.loss_func == 'smape':

        # 自定义SMAPE损失
        class SMAPE(nn.Module):
            def __init__(self):
                super(SMAPE, self).__init__()
            def forward(self, pred, true):
                return torch.mean(200 * torch.abs(pred - true) / (torch.abs(pred) + torch.abs(true) + 1e-8))
        criterion = SMAPE()
    
    # 学习率调度器配置
    if args.lradj == 'COS':     # Cosine退火调度器
        # Priority-4 rollback: restore the original cosine schedule without warmup.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            model_optim,
            T_max=args.tmax,
            eta_min=args.eta_min,
        )
    elif args.lradj == 'TST':       # OneCycle学习率策略
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=args.pct_start,
                                            epochs=args.train_epochs,
                                            max_lr=args.learning_rate)




# ===== 9. 训练循环 =====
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
            outputs = model(batch_x, ii)# 调用模型forward函数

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
                    (param for param in model.parameters() if param.requires_grad),
                    max_norm=args.grad_clip,
                )
            # 参数更新 =====
            model_optim.step()# 更新模型参数

        #记录epoch信息
        log = "Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time)
        print(log)
        with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
            f.write(log)
            f.write('\n')

        # wandb.log({'train cost per epoch': time.time() - epoch_time, "epoch": epoch})



# ===== 10. 验证集评估 =====
        train_loss = np.average(train_loss) # 平均训练损失
        vali_loss, vali_mae = vali(model, vali_data, vali_loader, criterion, args, device, ii)
            
        log = "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Vali MAE: {4:.7f}".format(
            epoch + 1, train_steps, train_loss, vali_loss, vali_mae)
        print(log)
        with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
            f.write(log)
            f.write('\n')

        # wandb.log({'Train Loss': train_loss, "Vali Loss": vali_loss, "w_l2s": model.w_l2s.item(), "epoch": epoch})
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": vali_loss,
            "val_mae": vali_mae,
            "lr": model_optim.param_groups[0]["lr"],
        })


        # 更新学习率
        if args.lradj in ['COS', 'TST']:
            scheduler.step()    # 调用学习率调度器
            log = "lr = {:.10f}".format(model_optim.param_groups[0]['lr'])
            # print(log)
            with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
                f.write(log)
                f.write('\n')
            # wandb.log({'lr': model_optim.param_groups[0]['lr'], "epoch": epoch})
        else:
            # 自定义学习率调整
            adjust_learning_rate(model_optim, epoch + 1, args)
            
        # 早停检查   
        early_stopping(vali_loss, model, args.pth_path)
        if early_stopping.early_stop:
            print("Early stopping")
            with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
                f.write("Early stopping")
                f.write('\n')
            break


# ===== 11. 测试集评估 =====
    # 加载最佳模型（早停时保存的）
    best_model_path = args.pth_path + '/' + 'checkpoint.pth'
    model.load_state_dict(torch.load(best_model_path))
    print("------------------------------------")


#   在测试集上评估
    mse, mae = test(model, test_data, test_loader, args, device, ii) #代码具体参数位置确定

    log = "mse = {:.4f}".format(mse)
    with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
        f.write(log)
        f.write('\n')
    log = "mae = {:.4f}".format(mae)
    with open(os.path.join(args.log_path, 'log.txt'), 'a') as f:
        f.write(log)
        f.write('\n')

    wandb.log({'mse': mse, "mae": mae, "epoch": epoch})
    run.finish()
