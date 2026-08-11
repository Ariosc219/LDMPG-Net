import os
import numpy as np
import torch
import torch.nn as nn
from torch import optim

from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from einops import rearrange
from layers.Embed import DataEmbedding, DataEmbedding_wo_time
from transformers.models.gpt2.configuration_gpt2 import GPT2Config

from models.LLM.utils.LLMwithGNN import GPT2withGNN, build_edges, construct_sequence, expand_edges, norm_weight, cosine_similarity_edges, expand_mask
from models.LLM.utils.RevIN import RevIN


class FlattenHead(nn.Module):
    """
    展平投影头 - 将高维特征映射到预测长度
    
    参数:
        n_vars: 变量数量（特征维度）
        nf: 输入特征维度
        target_window: 预测时间步长
        head_dropout: Dropout概率
    """
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)  # 展平最后两个维度
        self.linear = nn.Linear(nf, target_window)  # 线性投影
        self.dropout = nn.Dropout(head_dropout)  # Dropout层

    def forward(self, x):
        x = self.flatten(x) # [B, M, L, D] -> [B, M, L*D]
        x = self.linear(x)  # [B, M, target_window]
        x = self.dropout(x)  # 应用Dropout
        return x
    

class FSCA(nn.Module):
    """
    基于图神经网络和Transformer的多尺度时间序列预测模型 (FSCA)
    
    核心创新点:
    1. 时间序列分块处理
    2. 多尺度特征融合
    3. 图神经网络增强的Transformer
    4. 提示工程引导
    
    参数:
        configs: 配置参数对象
        device: 计算设备 (GPU/CPU)
    """
    
    def __init__(self, configs, device):
        super(FSCA, self).__init__()
        self.device = device    # 计算设备
        self.is_gpt = configs.is_gpt    # 是否使用GPT架构
        self.patch_size = configs.patch_size    # 分块大小
        self.pretrain = configs.pretrain    # 是否使用预训练模型
        self.stride = configs.stride    # 分块步长
        # 计算块数量
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1

        # 边界填充层（复制边缘值）
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride)) 
        self.patch_num += 1 # 填充后块数增加

        # assert self.patch_num % configs.split_len == 0
        
        # GPT2模型初始化
        if configs.is_gpt:  # 使用预训练模型
            if configs.pretrain:
                model_source = getattr(configs, 'gpt2_path', 'gpt2')
                local_files_only = os.path.isdir(model_source) or bool(
                    int(getattr(configs, 'offline', 0))
                )
                config = GPT2Config.from_pretrained(
                    model_source,
                    local_files_only=local_files_only,
                )

                # 自定义GPT2+GNN模型
                self.gpt2 = GPT2withGNN.from_pretrained(
                    model_source,
                    config=config,
                    args=configs,
                    local_files_only=local_files_only,
                )

                # 冻结参数策略
                if configs.freeze and configs.pretrain:
                    for i, (name, param) in enumerate(self.gpt2.named_parameters()):
                        if 'ln' in name or 'wpe' in name:   # 层归一化和位置编码可训练
                            param.requires_grad = True
                        elif 'gnn' in name:    # GNN层可训练
                            param.requires_grad = True
                        else:   # 其他层冻结
                            param.requires_grad = False

                # Tokenizer初始化
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    model_source,
                    trust_remote_code=True,
                    local_files_only=local_files_only,
                )
                # tokenizer = GPT2Tokenizer.from_pretrained("./local_gpt2", use_fast=False)

                # 填充token设置
                if self.tokenizer.eos_token:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    pad_token = '[PAD]'
                    self.tokenizer.add_special_tokens({'pad_token': pad_token})
                    self.tokenizer.pad_token = pad_token

            else:   # 不使用预训练
                print("------------------no pretrain------------------")
                self.gpt2 = GPT2Model(GPT2Config())

            # 调整GPT2层数
            self.gpt2.h = self.gpt2.h[:configs.gpt_layers]
            print("gpt2 = {}".format(self.gpt2))
            
        # 嵌入层初始化 (无时间信息)
        self.enc_embedding = DataEmbedding_wo_time(self.patch_size, 
                                            configs.d_model, configs.embed, configs.freq, configs.in_dropout)
        
        # ref TimeLLM
        # 输出投影层 (参考TimeLLM)
        self.d_ff = configs.d_ff
        self.head_nf = self.d_ff * self.patch_num
        self.output_projection = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                                 head_dropout=configs.out_dropout)
        
        

        # 将各层移至设备
        for layer in (self.gpt2, self.enc_embedding, self.output_projection):
            layer.to(device=device)
            layer.train()
        
        self.cnt = 0    # 计数器

        # 模型参数
        self.top_k = 5
        self.pred_len = configs.pred_len    # 预测长度
        self.seq_len = configs.seq_len      # 序列长度

        ### record
        self.split_len = configs.split_len  # 分割长度
        self.p_interval = self.patch_num // self.split_len  # 每段块数

        ### task_prompt
        # 提示工程初始化 ============================================
        self.edge_expand_num = configs.batch_size * configs.enc_in

        # 任务提示词
        task_prompt = f"Predict future sequences using previous data:"
        task_prompt_tok = self.tokenizer(task_prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        # 获取提示词嵌入
        self.task_prompt_embeddings = self.gpt2.get_input_embeddings()(task_prompt_tok.to(self.device))  # (batch, prompt_token, dim)
        
        # 扩展到批量大小
        self.task_prompt_embeddings_expand = self.task_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(device) 

        test = "Predict"
        test_tokens = self.tokenizer("Future", return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids

        decoded_text = self.tokenizer.decode(test_tokens[0])

        ### prompt format
        # 固定提示词
        fix_prompt = f"Predict future sequences using previous data:"
        fix_prompt_tok = self.tokenizer(fix_prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        self.fix_prompt_embeddings = self.gpt2.get_input_embeddings()(fix_prompt_tok.to(self.device))  # (1, L, dim)
        self.fix_prompt_embeddings_expand = self.fix_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(device)

        
        # 图结构初始化 =============================================
        ### graph
        # 构建序列结构 (块+提示词)
        self.sequence = construct_sequence(self.patch_num, fix_prompt_tok.shape[1], configs.split_len, task_prompt_tok.shape[1])
        
        # 构建边连接
        edges1, edges2, self.edge1_mask_ori = build_edges(self.sequence)
        len_edge1 = len(self.edge1_mask_ori)
        self.edges = torch.tensor(edges1, dtype=torch.long).t().contiguous()
        
        # 扩展掩码到批量大小
        self.edge1_mask = expand_mask(torch.tensor(self.edge1_mask_ori), self.edge_expand_num).to(device=device)

        #TODO eg. 4 * 5
        # 计算总提示长度
        self.total_prompt_len = self.patch_num + fix_prompt_tok.shape[1] * (self.split_len -1 ) + task_prompt_tok.shape[1] 
        assert len(self.sequence) == self.total_prompt_len 

        # 扩展边到批量大小
        self.B_edge_all = expand_edges(self.edges, self.edge_expand_num, self.total_prompt_len)
        self.B_edge_all = self.B_edge_all.to(device=device)

        ### large scale graph
        # 大尺度图初始化 ===========================================
        self.l_sequence = np.arange(1, max(self.sequence)+1)    # 大尺度序列
        l_edges1, _, self.l_edge1_mask_ori = build_edges(self.l_sequence)
        self.l_edges = torch.tensor(l_edges1, dtype=torch.long).t().contiguous()

        # 扩展大尺度边
        self.l_B_edge_all = expand_edges(self.l_edges, self.edge_expand_num, len(self.l_sequence))
        self.l_B_edge_all = self.l_B_edge_all.to(device=device)

        # 大尺度处理层 ============================================
        self.len_s = self.patch_num // configs.split_len
        if self.patch_num % configs.split_len != 0:
            self.len_s += 1
        # 大尺度特征压缩层
        self.large_layer1 = nn.Linear(self.len_s * configs.d_model, configs.d_model)
        self.len_p = fix_prompt_tok.shape[1]
        self.large_layer0 = nn.Linear(self.len_p * configs.d_model, configs.d_model)

        # 奇偶索引 (用于特征分割)
        self.odd_indices = np.where(self.sequence % 2 != 0)[0]
        self.even_indices = np.where(self.sequence % 2 == 0)[0]

        # 大尺度到小尺度映射层
        self.l2s = nn.Linear(configs.d_l_comp, configs.d_model)

        # 大尺度融合权重
        if configs.w_l2s_flag:
            self.w_l2s = nn.Parameter(torch.tensor(0.5, dtype=torch.float32).to(device=device))
        else:
            self.w_l2s = torch.tensor(configs.w_l2s_v, dtype=torch.float32).to(device=device)
        
        
        # 将大尺度处理层移至设备
        for layer in (self.large_layer1, self.large_layer0, self.l2s):
            layer.to(device=device)
            layer.train()

        # 特征分配矩阵 ============================================
        L_f = len(self.sequence)    # 精细尺度长度
        L_l = len(self.l_sequence)  # 大尺度长度

        # allocation matrix
        # 创建分配矩阵
        allocation_matrix = np.zeros((L_f, L_l), dtype=int)
        for i in range(L_f):
            for j in range(L_l):
                if self.sequence[i] == self.l_sequence[j]:
                    allocation_matrix[i, j] = 1

        # norm
        # 归一化处理
        column_sums = allocation_matrix.sum(axis=0)
        normalized_allocation_matrix = allocation_matrix / column_sums
        
        # to Tensor
        # 转换为张量并扩展
        self.allocation_tensor = torch.tensor(normalized_allocation_matrix, dtype=torch.float32)
        self.afc = self.allocation_tensor.unsqueeze(0).expand(self.edge_expand_num, -1, -1).to(device)

        # 归一化设置 =============================================
        self.revin_flag = configs.revin_flag    # 可逆归一化标志
        if self.revin_flag == 1:
            self.revin_layer = RevIN(1).to(device)  # 可逆归一化层

        
        # 模型参数存储 ===========================================
        self.B = configs.batch_size     # 批次大小
        self.enc_in = configs.enc_in    # 输入特征维度
        self.d_model = configs.d_model  # 模型维度

        self.maxof_l_sequence = int(max(self.l_sequence))   # 大尺度序列最大值
        pass

    def segment_points_variable(self, len, split_num):
        return [i * (len // split_num) for i in range(1, split_num)]

    def get_correspond_posi(self, ori, stride, patch_size):
        return ori * stride + patch_size
    
    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1) # B,M,L
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags
    

    def forward(self, x, itr):
        """
        前向传播函数
        
        参数:
            x: 输入序列 [B, L, M]
            itr: 当前迭代次数 (用于特殊控制)
        
        返回:
            outputs: 预测序列 [B, pred_len, M]
        """
        # 输入形状: [批次, 序列长度, 特征维度]
        # 获取输入张量的形状：批次(B), 序列长度(L), 特征维度(M)
        B, L, M = x.shape # torch.Size([32, 720, 1])

        
        # 动态调整批量相关参数 =====================================

        # 检查当前批次大小是否与初始化时不同（例如测试时可能使用不同的批次大小）
        if B != self.B: # for test wo drop_last批次大小变化时调整
            # 更新边缘扩展数量 = 当前批次大小 * 输入特征维度
            self.edge_expand_num = B * self.enc_in
            
            # 将任务提示词嵌入扩展到当前批次大小
            self.task_prompt_embeddings_expand = self.task_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device) 

            # 将固定提示词嵌入扩展到当前批次大小
            self.fix_prompt_embeddings_expand = self.fix_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device)

            # 扩展边缘掩码到当前批次大小
            self.edge1_mask = expand_mask(torch.tensor(self.edge1_mask_ori), self.edge_expand_num).to(device=self.device)

            # 扩展边连接索引到当前批次大小
            self.B_edge_all = expand_edges(self.edges, self.edge_expand_num, self.total_prompt_len)
            self.B_edge_all = self.B_edge_all.to(device=self.device)
            
            # 扩展大尺度图的边连接索引
            self.l_B_edge_all = expand_edges(self.l_edges, self.edge_expand_num, len(self.l_sequence))
            self.l_B_edge_all = self.l_B_edge_all.to(device=self.device)

            # 扩展特征分配矩阵到当前批次大小
            self.afc = self.allocation_tensor.unsqueeze(0).expand(self.edge_expand_num, -1, -1).to(self.device)

        # assert M == 1
        # 数据归一化 =============================================
        # 检查是否使用可逆归一化(RevIN)
        if self.revin_flag == 1:    
            x = self.revin_layer(x, 'norm')     # 应用可逆归一化层的归一化模式
        else:   # 标准归一化
            means = x.mean(1, keepdim=True).detach()    # 沿序列长度维度计算均值，保持维度以便广播
            x = x - means   # 中心化 减去均值，使数据以0为中心
            # 沿序列长度维度计算标准差，添加小常数防止除零
            # unbiased=False 表示使用总体标准差(n)而非样本标准差(n-1)
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False)+ 1e-5).detach()    # 计算标准差
            x /= stdev  # 除以标准差，使数据具有单位方差

        
        
        # 数据分块处理 ===========================================
        # 1. 重排维度: [B, L, M] -> [B, M, L]
        # 目的: 将特征维度移到中间位置，便于后续分块操作
        x = x.permute(0, 2, 1).contiguous() # B,M,L

        # 2. 边界填充
        # 目的: 确保分块后序列长度一致，避免信息丢失
        # 使用复制填充: 在序列末端复制填充步长(stride)大小的数据
        x = self.padding_patch_layer(x)     # 应用复制填充层
        
        # 3. 分块操作
        # 使用滑动窗口将序列分割为多个块
        # 参数:
        #   dimension=-1: 沿序列维度(L)操作
        #   size=self.patch_size: 每个块的大小
        #   step=self.stride: 滑动步长
        # 结果: [B, M, num_patches, patch_size]
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride) # B,M,N,P
        
        # 4. 重排维度: [B, M, num_patches, patch_size] -> [B*M, num_patches, patch_size]
        # 目的: 将批次和特征维度合并，便于并行处理
        # [B, M, num_patches, patch_size] -> [B*M, num_patches, patch_size]
        x = rearrange(x, 'b m n p -> (b m) n p') # (B,M),N,P

        # 嵌入层处理 =============================================
        # 将每个块通过嵌入层转换为向量表示
        # 输入: [B*M, num_patches, patch_size]
        # 输出: [B*M, num_patches, d_model]
        enc_out = self.enc_embedding(x) # (b m) n d

        
        # 多尺度输入构建 =========================================
        outputs = []    # 存储各段输出
        # 遍历每个分割段
        for i in range(self.split_len): # 分割为多个段落

            # 计算当前段起始和结束位置
            begin = i * self.p_interval
            # 结束位置: 如果是最后一段则到末尾，否则到下一段起始
            end = self.patch_num if i == (self.split_len - 1) else (i + 1) * self.p_interval

            # 最后一段处理
            if i == (self.split_len - 1):
                # 最后一段只添加块特征 （无提示词）
                outputs.append(torch.cat([enc_out[:, begin : end]], dim=1))
            else:
                # 添加块特征和固定提示词
                # [当前段块特征] + [固定提示词嵌入]
                outputs.append(torch.cat([enc_out[:, begin : end], self.fix_prompt_embeddings_expand], dim=1))

        # 添加任务提示词（单独一段）
        outputs.append(self.task_prompt_embeddings_expand)

        # 拼接所有段
        # 沿序列维度拼接: [段1, 段2, ..., 段k, 任务提示]
        # 结果形状: [B*M, total_length, d_model]
        outputs = torch.cat(outputs, dim=1) # print(outputs) BM, L, D

        

        # keep same order with torch.cat((edges1, edges2), dim=1)
        # 图边权重计算 ===========================================

        # 1. 计算边余弦相似度
        # 目的: 基于节点特征相似度动态确定边的重要性
        # 参数:
        #   outputs: 节点特征 [B*M, total_length, d_model]
        #   self.B_edge_all: 边连接索引 [2, num_edges]
        # 返回: 每条边的余弦相似度 [num_edges]
        self.B_edge_weights = cosine_similarity_edges(outputs, self.B_edge_all)
        
        # 2. 归一化边权重
        # 目的: 确保同组内的边权重和为1
        # 参数:
        #   self.B_edge_weights: 原始边权重
        #   self.edge1_mask: 分组掩码（标识每条边所属组）
         # 返回: 归一化后的边权重 [num_edges]
        self.B_edge_weights_norm = norm_weight(self.B_edge_weights, self.edge1_mask)



        # large scale
        # 大尺度特征提取 =========================================
        # 1. 提取奇数索引特征 (块特征)
        outputs_odd = outputs[:, self.odd_indices]
        # 处理奇数维度问题
        if outputs_odd.shape[1] % 2 != 0:
            padding = torch.zeros((outputs_odd.shape[0], 1, outputs_odd.shape[2]), dtype=outputs_odd.dtype, device=outputs_odd.device)
            outputs_odd = torch.cat([outputs_odd, padding], dim=1)

        
        # 3. 大尺度特征处理
        # 块特征处理otputs1
        # 提示词特征处理outputs0
        outputs1 = outputs_odd.reshape(self.edge_expand_num, -1, self.len_s * self.d_model).detach().clone()
        outputs0 = outputs[:, self.even_indices].reshape(self.edge_expand_num, -1, self.len_p * self.d_model).detach().clone()

        outputs1 = self.large_layer1(outputs1) # BM D
        outputs0 = self.large_layer0(outputs0)

        # 4. 特征堆叠与重塑
        stacked = torch.stack((outputs1, outputs0), dim=2)  # eg B, 2, 2, 768
        outputs_l = stacked.reshape(
            self.edge_expand_num,
            self.maxof_l_sequence,
            self.d_model,
        )



        # GPT2 + GNN 处理 ========================================
        if self.is_gpt:
            outputs = self.gpt2(inputs_embeds=outputs, edge_index_all=self.B_edge_all, \
                edge_weight_all=self.B_edge_weights_norm, large_flag=0, \
                l_inputs_embeds = outputs_l, \
                edge_index_all_l = self.l_B_edge_all, \
                odd_indices = self.odd_indices, \
                even_indices = self.even_indices, \
                edge_expand_num = self.edge_expand_num, \
                large_layer1 = self.large_layer1, \
                large_layer0 = self.large_layer0, \
                maxof_l_sequence = self.maxof_l_sequence, \
                afc = self.afc, \
                l2s = self.l2s, \
                len_s = self.len_s, \
                len_p = self.len_p,
                w_l2s = self.w_l2s
                ).last_hidden_state

        
        # 输出投影 ===============================================（用了什么投影 ）
        # ref TimeLLM
         # 1. 特征维度裁剪
        outputs = outputs[:, :, :self.d_ff]
        # 2. 重塑维度: [B*M, L, D] -> [B, M, L, D]
        outputs = torch.reshape(
            outputs, (-1, M, outputs.shape[-2], outputs.shape[-1]))
        # 3. 维度重排: [B, M, L, D] -> [B, M, D, L]
        outputs = outputs.permute(0, 1, 3, 2).contiguous()
        # 4. 输出投影: [B, M, D, L] -> [B, M, pred_len]
        outputs = self.output_projection(outputs[:, :, :, -self.patch_num:])
        # 5. 维度重排: [B, M, pred_len] -> [B, pred_len, M]
        outputs = outputs.permute(0, 2, 1).contiguous()

        
        # 反归一化 ===============================================
        if self.revin_flag == 1:    # 可逆归一化
            outputs = self.revin_layer(outputs, 'denorm')
        else:   # 标准反归一化
            outputs = outputs * stdev   # 恢复方差
            outputs = outputs + means   # 恢复均值

        return outputs
