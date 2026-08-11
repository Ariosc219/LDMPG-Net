import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm   # 进度条工具

from datetime import datetime
from distutils.util import strtobool
import pandas as pd

# 导入自定义指标计算函数
from utils.metrics import metric
# 设置Matplotlib后端为非交互模式（适合服务器环境）
plt.switch_backend('agg')


def adjust_learning_rate(optimizer, epoch, args):
    """
        根据epoch调整学习率（支持多种策略）

        参数:
            optimizer: 优化器对象
            scheduler: 学习率调度器
            epoch: 当前epoch数
            args: 命令行参数对象

        学习率调整策略:
            type1: 前3epoch使用初始学习率，之后每epoch衰减
            type2: 预定义的固定学习率时间表
            type3: 指数衰减
            type4: 指数衰减（从第一epoch开始）
            type5: 指数衰减（从第一epoch开始）
            PEMS: 特定数据集的衰减策略
            constant: 恒定学习率
        """

    if args.lradj == 'type1':
        # 前3epoch不变，之后每epoch衰减10%
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'type2':
        # 预定义的学习率时间表
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        # 指数衰减 (decay_fac为衰减因子)
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (args.decay_fac ** ((epoch - 3) // 1))}
    elif args.lradj == 'type4':
        # 指数衰减 (从第一epoch开始)
        lr_adjust = {epoch: args.learning_rate * (args.decay_fac ** (epoch // 1))}
    elif args.lradj == 'type5':
        # 指数衰减 (从第一epoch开始，偏移1)
        lr_adjust = {epoch: args.learning_rate * (args.decay_fac ** ((epoch - 1) // 1))}
    elif args.lradj == 'PEMS':
         # 特定于PEMS数据集的衰减策略
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj == 'constant':
        # 恒定学习率
        lr_adjust = {epoch: args.learning_rate}
    else:
        args.learning_rate = 1e-4
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    
    # print("lr_adjust = {}".format(lr_adjust))
    # wandb.log({'lr': lr_adjust[epoch], "epoch": epoch})

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        # Priority-4 rollback: custom schedules also use one uniform learning rate.
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

class EarlyStopping:
    """
        早停机制类，监控验证损失并在不再改善时停止训练
    
        参数:
            patience: 在停止前等待的epoch数
            verbose: 是否打印详细信息
            delta: 被视为改善的最小变化量
    """
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0    # 计数器（无改善的epoch数）
        self.best_score = None  # 最佳得分
        self.early_stop = False     # 是否停止标志
        self.val_loss_min = np.Inf      # 最小验证损失（初始为无穷大）
        self.delta = delta      # 最小改善阈值

    def __call__(self, val_loss, model, path):
        score = -val_loss# 将损失转换为得分（负损失，越大越好）
        """
        每次验证后调用，决定是否早停
        
        参数:
            val_loss: 当前验证损失
            model: 模型对象
            path: 模型保存路径
        """

        # 初始化最佳得分
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        # 检查是否有改善（考虑delta阈值）
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        """保存模型检查点"""

        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        # 保存模型状态
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        # 更新最小损失值
        self.val_loss_min = val_loss


class dotdict(dict):
    """
    支持点表示法访问的字典类
    
    示例:
        d = dotdict({'key': 'value'})
        d.key  # 输出 'value'
    """
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    """
    标准缩放器类（均值为0，标准差为1）
    
    参数:
        mean: 均值
        std: 标准差
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        """应用标准化转换"""
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        """逆转换（恢复原始数据）"""
        return (data * self.std) + self.mean


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    可视化真实值和预测值
    
    参数:
        true: 真实值序列
        preds: 预测值序列（可选）
        name: 保存图像的文件名
    """

    plt.figure()    # 创建新图像
    plt.plot(true, label='GroundTruth', linewidth=2)    # 绘制真实值
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)    # 绘制预测值
    plt.legend()    # 显示图例
    plt.savefig(name, bbox_inches='tight')  # 保存图像


def convert_tsf_to_dataframe(
    full_file_path_and_name,
    replace_missing_vals_with="NaN",
    value_column_name="series_value",
):
    """
    将.tsf格式的时间序列文件转换为Pandas DataFrame
    
    参数:
        full_file_path_and_name: .tsf文件完整路径
        replace_missing_vals_with: 缺失值替换符
        value_column_name: 值列名称
    
    返回:
        loaded_data: 包含时间序列的DataFrame
        frequency: 数据频率
        forecast_horizon: 预测范围
        contain_missing_values: 是否包含缺失值
        contain_equal_length: 序列是否等长
    """

    # 初始化变量
    col_names = []
    col_types = []
    all_data = {}
    line_count = 0
    frequency = None
    forecast_horizon = None
    contain_missing_values = None
    contain_equal_length = None
    found_data_tag = False
    found_data_section = False
    started_reading_data_section = False

    # 打开文件并逐行读取
    with open(full_file_path_and_name, "r", encoding="cp1252") as file:
        for line in file:
            # Strip white space from start/end of line
            line = line.strip() # 去除首尾空白

            if line:
                # 元数据部分（以@开头）
                if line.startswith("@"):  # Read meta-data
                    if not line.startswith("@data"):
                        line_content = line.split(" ")
                        # 属性定义
                        if line.startswith("@attribute"):
                            if (
                                len(line_content) != 3
                            ):  # Attributes have both name and type
                                raise Exception("Invalid meta-data specification.")

                            col_names.append(line_content[1])
                            col_types.append(line_content[2])
                        # 其他元数据    
                        else:
                            if (
                                len(line_content) != 2
                            ):  # Other meta-data have only values
                                raise Exception("Invalid meta-data specification.")

                            if line.startswith("@frequency"):   #频率
                                frequency = line_content[1]
                            elif line.startswith("@horizon"):   #预测范围
                                forecast_horizon = int(line_content[1])
                            elif line.startswith("@missing"):   #是否包含缺失值
                                contain_missing_values = bool(
                                    strtobool(line_content[1])
                                )
                            elif line.startswith("@equallength"):   #序列是否等长
                                contain_equal_length = bool(strtobool(line_content[1]))

                    else:
                        # 检查是否有属性定义
                        if len(col_names) == 0:
                            raise Exception(
                                "Missing attribute section. Attribute section must come before data."
                            )

                        found_data_tag = True




                # 数据部分
                elif not line.startswith("#"):
                    # 检查是否有属性定义
                    if len(col_names) == 0:
                        raise Exception(
                            "Missing attribute section. Attribute section must come before data."
                        )
                    elif not found_data_tag:
                        raise Exception("Missing @data tag.")
                    else:
                        # 开始读取数据
                        if not started_reading_data_section:
                            started_reading_data_section = True
                            found_data_section = True
                            all_series = []

                            for col in col_names:
                                all_data[col] = []

                        # 分割数据行
                        full_info = line.split(":")

                        if len(full_info) != (len(col_names) + 1):
                            raise Exception("Missing attributes/values in series.")

                        # 处理序列数据
                        series = full_info[len(full_info) - 1]
                        series = series.split(",")

                        if len(series) == 0:
                            raise Exception(
                                "A given series should contains a set of comma separated numeric values. At least one numeric value should be there in a series. Missing values should be indicated with ? symbol"
                            )

                        numeric_series = []

                        for val in series:
                            if val == "?":
                                numeric_series.append(replace_missing_vals_with)
                            else:
                                numeric_series.append(float(val))

                        if numeric_series.count(replace_missing_vals_with) == len(
                            numeric_series
                        ):
                            raise Exception(
                                "All series values are missing. A given series should contains a set of comma separated numeric values. At least one numeric value should be there in a series."
                            )

                        all_series.append(pd.Series(numeric_series).array)

                        # 添加到数据字典
                        for i in range(len(col_names)):
                            att_val = None
                            if col_types[i] == "numeric":
                                att_val = int(full_info[i])
                            elif col_types[i] == "string":
                                att_val = str(full_info[i])
                            elif col_types[i] == "date":
                                att_val = datetime.strptime(
                                    full_info[i], "%Y-%m-%d %H-%M-%S"
                                )
                            else:
                                raise Exception(
                                    "Invalid attribute type."
                                )  # Currently, the code supports only numeric, string and date types. Extend this as required.

                            if att_val is None:
                                raise Exception("Invalid attribute value.")
                            else:
                                # 添加序列数据
                                all_data[col_names[i]].append(att_val)

                line_count = line_count + 1

         # 错误检查
        if line_count == 0:
            raise Exception("Empty file.")
        if len(col_names) == 0:
            raise Exception("Missing attribute section.")
        if not found_data_section:
            raise Exception("Missing series information under data section.")

        all_data[value_column_name] = all_series
        
        
        # 创建DataFrame并返回
        loaded_data = pd.DataFrame(all_data)

        return (
            loaded_data,
            frequency,
            forecast_horizon,
            contain_missing_values,
            contain_equal_length,
        )


def vali(model, vali_data, vali_loader, criterion, args, device, itr):
    """
        在验证集上评估模型性能
    
        参数:
            model: 模型对象
            vali_data: 验证数据集
            vali_loader: 验证数据加载器
            criterion: 损失函数
            args: 命令行参数
            device: 计算设备
            itr: 当前迭代次数
    
        返回:
            total_loss: 平均验证损失
            total_mae: 平均验证 MAE
    """
    total_loss = []
    total_mae = []

    # 设置模型为评估模式（部分模型需要特殊处理）
    # if args.model == 'PatchTST' or args.model == 'DLinear' or args.model == 'TCN':
    #     model.eval()    # 设置为标准评估模式
    # else:
    #     # 对FSCA模型的特定层设置评估模式
    #     for attr in ['in_layer', 'out_layer', 'enc_embedding', 'output_projection', 'large_layer1', 'large_layer0', 'l2s']:
    #         if hasattr(model, attr):
    #             getattr(model, attr).eval()
    #     # 对GPT2中的GNN层设置评估模式
    #     for attr in ['gnn_layer', 'gnn_layer_l']:
    #         if hasattr(model.gpt2, attr):
    #             getattr(model.gpt2, attr).eval()
    model.eval()

    # 禁用梯度计算
    with torch.no_grad():
        # 遍历验证集批次
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(vali_loader)):
            # 测试模式下只处理前4个批次
            if args.test_flag == 1:
                if i > 3:
                    break

            # 数据移至设备
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float()

            # 时间特征移至设备
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            # 模型预测
            outputs = model(batch_x, itr)
            
            
            # 提取预测部分（最后pred_len个时间步）
            outputs = outputs[:, -args.pred_len:, :]
            batch_y = batch_y[:, -args.pred_len:, :].to(device)

             # 计算损失
            pred = outputs.detach().cpu()
            true = batch_y.detach().cpu()

            loss = criterion(pred, true)
            total_loss.append(loss)
            total_mae.append(torch.mean(torch.abs(pred - true)).item())
            
    # 计算平均损失
    total_loss = np.average(total_loss)
    total_mae = np.average(total_mae)


    # 恢复模型为训练模式（部分模型需要特殊处理） 
    if args.model == 'PatchTST' or args.model == 'DLinear' or args.model == 'TCN':
        model.train()   # 标准训练模式

    else:
        # 对FSCA模型的特定层设置训练模式
        for attr in ['in_layer', 'out_layer', 'enc_embedding', 'output_projection', 'large_layer1', 'large_layer0', 'l2s']:
            if hasattr(model, attr):
                getattr(model, attr).train()
        # 对GPT2中的GNN层设置训练模式
        for attr in ['gnn_layer', 'gnn_layer_l']:
            if hasattr(model.gpt2, attr):
                getattr(model.gpt2, attr).train()


    return total_loss, total_mae

def MASE(x, freq, pred, true):
    """
        计算平均绝对尺度误差 (MASE)
        
        参数:
            x: 完整历史序列
            freq: 季节性频率
            pred: 预测值
            true: 真实值
        
        返回:
            MASE值
    """
    # 计算季节性基准误差
    masep = np.mean(np.abs(x[:, freq:] - x[:, :-freq]))
    # 计算预测误差与基准误差的比例
    return np.mean(np.abs(pred - true) / (masep + 1e-8))


def cal_metric(preds, trues):
    """
        计算多个评估指标
        
        参数:
            preds: 预测值列表（每个元素为一个批次的预测）
            trues: 真实值列表（每个元素为一个批次的真实值）
        
        返回:
            mae, mse, rmse, mape, mspe, smape, nd: 多种评估指标
    """
    # 拼接所有批次的预测和真实值
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    # 打印初始形状（调试信息）
    print('test shape:', preds.shape, trues.shape)

    # 重塑数据为 [总样本数, 时间步长, 特征维度]
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    
    # 打印重塑后的形状（调试信息）
    print('test shape:', preds.shape, trues.shape)

    # 计算所有评估指标
    mae, mse, rmse, mape, mspe, smape, nd = metric(preds, trues)
    # print('mae:{:.4f}, mse:{:.4f}, rmse:{:.4f}, smape:{:.4f}, mases:{:.4f}'.format(mae, mse, rmse, smape, mases))
    # 格式化输出主要指标
    print('mae:{:.8f}, mse:{:.8f}, rmse:{:.8f}, smape:{:.8f}'.format(mae, mse, rmse, smape))

    return mae, mse, rmse, mape, mspe, smape, nd


def test(model, test_data, test_loader, args, device, itr):
    """
    在测试集上评估模型性能
    
    参数:
        model: 模型对象
        test_data: 测试数据集
        test_loader: 测试数据加载器
        args: 命令行参数
        device: 计算设备
        itr: 当前迭代次数
    
    返回:
        mse, mae: 均方误差和平均绝对误差
    """
    # 初始化存储列表
    preds = []  # 预测值
    trues = []  # 真实值
    # mases = []

    # 设置模型为评估模式
    model.eval()

    # 禁用梯度计算
    with torch.no_grad():

        # 遍历测试集批次
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(test_loader)):
            # if args.test_flag == 1:
            #     if i > 3:
            #         break

            # 数据移至设备
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float()

            # 模型预测（使用最近的历史序列
            outputs = model(batch_x[:, -args.seq_len:, :], itr)

            
            # 跳过空输出（错误处理）
            if outputs == None:
                continue
            
            # 提取预测部分（最后pred_len个时间步）
            outputs = outputs[:, -args.pred_len:, :]
            batch_y = batch_y[:, -args.pred_len:, :].to(device)

            # 转换为numpy数组并移至CPU
            pred = outputs.detach().cpu().numpy()
            true = batch_y.detach().cpu().numpy()
            
            # 收集当前批次的预测和真实值
            preds.append(pred)
            trues.append(true)

    # 计算评估指标
    mae, mse, rmse, mape, mspe, smape, nd = cal_metric(preds, trues)

    # 返回最重要的两个指标
    return mse, mae


def load_content(args):
    """
    根据数据集名称加载提示内容
    
    参数:
        args: 命令行参数对象
    
    返回:
        content: 加载的文本内容
    """

    # 确定数据集对应的文件名
    if 'ETT' in args.data:
        file = 'ETT'
    elif args.data in ["CY", "HD", "SJS"]:
        file = 'electricity_self'
    elif args.data in ['sl', 'wzp', 'yh']:
        file = 'pv_self'
    else:
        file = args.data
    
    # 从文件加载内容
    with open('./datasets/prompt_bank/{0}.txt'.format(file), 'r') as f:
        content = f.read()
    return content
