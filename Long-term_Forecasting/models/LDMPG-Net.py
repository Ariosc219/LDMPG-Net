import math
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from transformers import GPT2Config, GPT2Tokenizer
from embed import DataEmbedding_wo_time
from models.utils.LLMwithGNN import (
    GPT2withGNN,
    build_edges,
    build_chain_edges,
    construct_sequence,
    expand_edges,
    norm_weight,
    cosine_similarity_edges,
    expand_mask,
    initial_scale_weight_logits,
)
from models.utils.RevIN import RevIN


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class MultiScalePyramidEmbedding(nn.Module):
    def __init__(self, configs, device):
        super(MultiScalePyramidEmbedding, self).__init__()
        self.device = device
        self.use_pyramid_fusion = bool(int(getattr(configs, 'pyramid_fusion', 1)))
        self.fusion_dropout = float(getattr(configs, 'ms_fusion_dropout', 0.0))
        self.base_scale_weight = float(getattr(configs, 'ms_base_scale_weight', 0.8))
        self.extra_scale_decay = float(getattr(configs, 'ms_extra_scale_decay', 0.5))
        raw_factors = configs.multiscale_factors if hasattr(configs, 'multiscale_factors') else [1.0, 0.5, 0.25]
        self.scale_factors = [float(factor) for factor in raw_factors if float(factor) > 0]
        if len(self.scale_factors) == 0:
            self.scale_factors = [1.0]
        self.num_scales = len(self.scale_factors)
        self.base_patch_size = configs.patch_size
        self.base_stride = configs.stride
        self.base_patch_num = (configs.seq_len - self.base_patch_size) // self.base_stride + 2

        self.embeddings = nn.ModuleList()
        self.patch_sizes = []
        self.strides = []
        for factor in self.scale_factors:
            patch_size = max(2, int(self.base_patch_size * factor))
            stride = max(1, int(self.base_stride * factor))
            self.patch_sizes.append(patch_size)
            self.strides.append(stride)
            self.embeddings.append(
                DataEmbedding_wo_time(patch_size, configs.d_model, configs.embed, configs.freq, configs.in_dropout)
            )

        self.pyramid_fusion = nn.ModuleList()
        for _ in range(self.num_scales - 1):
            self.pyramid_fusion.append(nn.Sequential(
                nn.Linear(configs.d_model * 2, configs.d_model),
                nn.ReLU(),
                nn.LayerNorm(configs.d_model),
                nn.Dropout(self.fusion_dropout)
            ))

        self.final_fusion = nn.Sequential(
            nn.Linear(configs.d_model * self.num_scales, configs.d_model),
            nn.ReLU(),
            nn.LayerNorm(configs.d_model),
            nn.Dropout(self.fusion_dropout)
        )
        self.scale_weight_logits = nn.Parameter(initial_scale_weight_logits(
            self.num_scales,
            base_weight=self.base_scale_weight,
            extra_decay=self.extra_scale_decay,
        ))

    def _extract_patches(self, x, patch_size, stride):
        padding_layer = nn.ReplicationPad1d((0, stride)).to(x.device)
        x_padded = padding_layer(x)
        patches = x_padded.unfold(dimension=-1, size=patch_size, step=stride)
        patches = rearrange(patches, 'b m n p -> (b m) n p')
        return patches

    def forward(self, x):
        scale_features = []
        for embedding, patch_size, stride in zip(self.embeddings, self.patch_sizes, self.strides):
            patches = self._extract_patches(x, patch_size, stride)
            features = embedding(patches)
            if features.shape[1] != self.base_patch_num:
                features = torch.nn.functional.interpolate(
                    features.permute(0, 2, 1),
                    size=self.base_patch_num,
                    mode='linear',
                    align_corners=False
                ).permute(0, 2, 1)
            scale_features.append(features)

        scale_weights = torch.softmax(self.scale_weight_logits, dim=0)
        weighted_features = [feat * scale_weights[i] for i, feat in enumerate(scale_features)]
        if self.num_scales > 1 and self.use_pyramid_fusion:
            aligned_features = weighted_features.copy()
            for i in range(self.num_scales - 2, -1, -1):
                coarse_feat = aligned_features[i + 1]
                fine_feat = aligned_features[i]
                combined = torch.cat([fine_feat, coarse_feat], dim=-1)
                fused = self.pyramid_fusion[i](combined)
                aligned_features[i] = fine_feat + fused
        else:
            aligned_features = weighted_features

        concatenated = torch.cat(aligned_features, dim=-1)
        fused_embedding = self.final_fusion(concatenated)
        return fused_embedding, aligned_features


class LDMPG_Net(nn.Module):
    """
    A1版本：在现有多尺度嵌入基础上，把单个大尺度图升级为多个 coarse graph。
    改动尽量限制在图构建与GPT2withGNN接口。
    """
    def __init__(self, configs, device):
        super(LDMPG_Net, self).__init__()
        self.device = device

        if not hasattr(configs, 'multiscale_factors'):
            configs.multiscale_factors = [1.0, 0.5, 0.25]
        configs.multiscale_factors = [float(factor) for factor in configs.multiscale_factors if float(factor) > 0]
        if len(configs.multiscale_factors) == 0:
            configs.multiscale_factors = [1.0]

        self.multiscale_embedding = MultiScalePyramidEmbedding(configs, device)
        self.is_gpt = configs.is_gpt
        self.pretrain = configs.pretrain
        self.ms_dynamic_edge_weight = bool(int(getattr(configs, 'ms_dynamic_edge_weight', 1)))
        self.stride = configs.stride
        self.patch_size = configs.patch_size
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.patch_num += 1

        if configs.is_gpt:
            if configs.pretrain:
                config = GPT2Config.from_pretrained('/root/autodl-tmp/FSCA_Plus/local_gpt2')
                self.gpt2 = GPT2withGNN.from_pretrained('/root/autodl-tmp/FSCA_Plus/local_gpt2', config=config, args=configs)
                if configs.freeze and configs.pretrain:
                    multiscale_trainable_prefixes = (
                        'ms_residual_gates',
                        'ms_fusion_logits',
                        'ms_fusion_gate',
                        'ms_scale_embeddings',
                    )
                    unfreeze_multiscale_gates = bool(int(getattr(configs, 'ms_unfreeze_gates', 1)))
                    for name, param in self.gpt2.named_parameters():
                        is_multiscale_gate = any(
                            name == prefix or name.startswith(prefix + '.')
                            for prefix in multiscale_trainable_prefixes
                        )
                        param.requires_grad = (
                            'ln' in name
                            or 'wpe' in name
                            or 'gnn' in name
                            or (unfreeze_multiscale_gates and is_multiscale_gate)
                        )

                    if unfreeze_multiscale_gates:
                        frozen_multiscale_gates = [
                            name
                            for name, param in self.gpt2.named_parameters()
                            if any(
                                name == prefix or name.startswith(prefix + '.')
                                for prefix in multiscale_trainable_prefixes
                            )
                            and not param.requires_grad
                        ]
                        if frozen_multiscale_gates:
                            raise RuntimeError(
                                'The following multi-scale parameter groups were expected to be trainable '
                                f'but remain frozen: {frozen_multiscale_gates}'
                            )
                        print(
                            'Explicitly unfrozen multi-scale parameter groups: '
                            + ', '.join(multiscale_trainable_prefixes)
                        )
                self.tokenizer = GPT2Tokenizer.from_pretrained('/root/autodl-tmp/FSCA_Plus/local_gpt2', trust_remote_code=True, local_files_only=True)
                if self.tokenizer.eos_token:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    pad_token = '[PAD]'
                    self.tokenizer.add_special_tokens({'pad_token': pad_token})
                    self.tokenizer.pad_token = pad_token
            else:
                raise NotImplementedError('This A1 file assumes GPT pretrain path as in your current project.')

            self.gpt2.h = self.gpt2.h[:configs.gpt_layers]
            self.gpt2 = self.gpt2.to(self.device)

        self.d_ff = configs.d_ff
        self.head_nf = self.d_ff * self.patch_num
        self.output_projection = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.out_dropout).to(self.device)

        self.edge_expand_num = configs.batch_size * configs.enc_in

        prompt_variant = getattr(configs, 'prompt_variant', 'legacy')
        legacy_prompt = "Predict future sequences using previous data:"
        if prompt_variant == 'legacy':
            task_prompt = legacy_prompt
            fix_prompt = legacy_prompt
            task_prompt_tok = self.tokenizer(
                task_prompt, return_tensors="pt", padding=True,
                truncation=True, max_length=2048
            )
            fix_prompt_tok = self.tokenizer(
                fix_prompt, return_tensors="pt", padding=True,
                truncation=True, max_length=2048
            )
            task_prompt_tok_ids = task_prompt_tok.input_ids.to(self.device)
            fix_prompt_tok_ids = fix_prompt_tok.input_ids.to(self.device)
        elif prompt_variant == 'horizon_distinct':
            task_prompt = (
                f"Forecast the next {configs.pred_len} time steps from the "
                "historical sequence."
            )
            fix_prompt = "Next segment:"
            # Joint padding preserves the graph's equal prompt-length invariant.
            prompt_tokens = self.tokenizer(
                [task_prompt, fix_prompt], return_tensors="pt", padding=True,
                truncation=True, max_length=2048
            )
            task_prompt_tok_ids = prompt_tokens.input_ids[0:1].to(self.device)
            fix_prompt_tok_ids = prompt_tokens.input_ids[1:2].to(self.device)
        else:
            raise ValueError(f"Unsupported prompt_variant: {prompt_variant}")

        print(
            "prompt_variant={} task_prompt={!r} fix_prompt={!r}".format(
                prompt_variant, task_prompt, fix_prompt
            )
        )
        gpt2_embeddings = self.gpt2.get_input_embeddings()
        self.task_prompt_embeddings = gpt2_embeddings(task_prompt_tok_ids)
        self.fix_prompt_embeddings = gpt2_embeddings(fix_prompt_tok_ids)

        self.task_prompt_embeddings_expand = self.task_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device)
        self.fix_prompt_embeddings_expand = self.fix_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device)

        self.split_len = configs.split_len
        self.p_interval = self.patch_num // self.split_len

        fix_prompt_len = fix_prompt_tok_ids.shape[1]
        task_prompt_len = task_prompt_tok_ids.shape[1]
        if fix_prompt_len != task_prompt_len:
            raise RuntimeError('Legacy fixed and task prompts must tokenize to the same length.')

        self.sequence = construct_sequence(self.patch_num, fix_prompt_len, configs.split_len, task_prompt_len)
        edges1, _, self.edge1_mask_ori = build_edges(self.sequence)
        self.edges = torch.tensor(edges1, dtype=torch.long).t().contiguous()
        self.edge1_mask = expand_mask(torch.tensor(self.edge1_mask_ori), self.edge_expand_num).to(device=self.device)

        self.total_prompt_len = self.patch_num + fix_prompt_len * (self.split_len - 1) + task_prompt_len
        self.B_edge_all = expand_edges(self.edges, self.edge_expand_num, self.total_prompt_len).to(device=self.device)

        # ===== 原始第1层 coarse graph（保留原逻辑） =====
        self.len_s = self.patch_num // configs.split_len
        if self.patch_num % configs.split_len != 0:
            self.len_s += 1
        self.fix_prompt_len = fix_prompt_len
        self.task_prompt_len = task_prompt_len
        self.len_p = max(fix_prompt_len, task_prompt_len)
        self.large_layer1 = nn.Linear(self.len_s * configs.d_model, configs.d_model)
        self.large_layer0 = nn.Linear(self.len_p * configs.d_model, configs.d_model)

        self.odd_indices = np.where(self.sequence % 2 != 0)[0]
        self.even_indices = np.where(self.sequence % 2 == 0)[0]

        self.l_sequence = np.arange(1, max(self.sequence) + 1)
        l_edges1, _, self.l_edge1_mask_ori = build_edges(self.l_sequence)
        self.l_edges = torch.tensor(l_edges1, dtype=torch.long).t().contiguous()
        self.l_B_edge_all = expand_edges(self.l_edges, self.edge_expand_num, len(self.l_sequence)).to(self.device)
        self.maxof_l_sequence = int(max(self.l_sequence))

        # ===== A1：多层 coarse graph =====
        self.graph_scale_factors = [1.0]
        for factor in configs.multiscale_factors:
            if factor < 1.0 and factor not in self.graph_scale_factors:
                self.graph_scale_factors.append(factor)
        self.num_coarse_scales = len(self.graph_scale_factors)
        self.ms_sequence_lengths = []
        self.ms_edges = []
        self.ms_B_edge_all = []
        self.ms_allocation_tensors = []
        self.ms_base_to_coarse_tensors = []
        self.ms_afc = []
        self.ms_l2s = nn.ModuleList()

        if configs.w_l2s_flag:
            self.ms_w_l2s = nn.ParameterList([
                nn.Parameter(torch.tensor(0.5, dtype=torch.float32, device=self.device))
                for _ in range(self.num_coarse_scales)
            ])
        else:
            self.ms_w_l2s = [torch.tensor(configs.w_l2s_v, dtype=torch.float32, device=self.device)
                             for _ in range(self.num_coarse_scales)]

        base_allocation = self._build_original_fine_to_large_allocation()

        for scale_idx, factor in enumerate(self.graph_scale_factors):
            if scale_idx == 0:
                coarse_len = self.maxof_l_sequence
            else:
                coarse_len = max(1, int(math.ceil(self.maxof_l_sequence * factor)))

            self.ms_sequence_lengths.append(coarse_len)

            if scale_idx == 0:
                cur_edges = self.l_edges.clone()
            else:
                cur_edges_np, _, _ = build_chain_edges(coarse_len)
                cur_edges = torch.tensor(cur_edges_np, dtype=torch.long).t().contiguous()
            self.ms_edges.append(cur_edges)
            self.ms_B_edge_all.append(expand_edges(cur_edges, self.edge_expand_num, coarse_len).to(self.device))

            if scale_idx == 0:
                base_to_coarse = torch.eye(self.maxof_l_sequence, dtype=torch.float32)
                allocation_tensor = base_allocation
            else:
                base_to_coarse = self._build_factor_allocation(self.maxof_l_sequence, coarse_len)
                allocation_tensor = torch.matmul(base_allocation, base_to_coarse)

            self.ms_base_to_coarse_tensors.append(base_to_coarse)
            self.ms_allocation_tensors.append(allocation_tensor)
            self.ms_afc.append(allocation_tensor.unsqueeze(0).expand(self.edge_expand_num, -1, -1).to(self.device))
            self.ms_l2s.append(nn.Linear(configs.d_l_comp, configs.d_model))

        self.revin_flag = configs.revin_flag
        if self.revin_flag == 1:
            self.revin_layer = RevIN(1).to(self.device)

        self.B = configs.batch_size
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len

        layers_to_device = [
            self.gpt2, self.output_projection, self.large_layer1, self.large_layer0,
            self.multiscale_embedding, self.ms_l2s
        ]
        for layer in layers_to_device:
            if layer is not None:
                layer.to(device=self.device)

    def _build_original_fine_to_large_allocation(self):
        allocation = np.zeros((len(self.sequence), len(self.l_sequence)), dtype=np.float32)
        for fine_idx, semantic_id in enumerate(self.sequence):
            coarse_idx = int(semantic_id) - 1
            allocation[fine_idx, coarse_idx] = 1.0
        return torch.tensor(allocation, dtype=torch.float32)

    def _build_factor_allocation(self, source_len, target_len):
        allocation = np.zeros((source_len, target_len), dtype=np.float32)
        if target_len <= 1:
            allocation[:, 0] = 1.0 / max(source_len, 1)
            return torch.tensor(allocation, dtype=torch.float32)

        group_size = int(math.ceil(float(source_len) / float(target_len)))
        for source_idx in range(source_len):
            target_idx = min(source_idx // group_size, target_len - 1)
            allocation[source_idx, target_idx] = 1.0
        column_sums = allocation.sum(axis=0, keepdims=True)
        column_sums[column_sums == 0] = 1.0
        allocation = allocation / column_sums
        return torch.tensor(allocation, dtype=torch.float32)

    def _update_batch_dependent_tensors(self, B, M):
        self.B = B
        self.enc_in = M
        self.edge_expand_num = B * M

        self.B_edge_all = expand_edges(self.edges, self.edge_expand_num, self.total_prompt_len).to(device=self.device)
        self.l_B_edge_all = expand_edges(self.l_edges, self.edge_expand_num, len(self.l_sequence)).to(device=self.device)
        self.edge1_mask = expand_mask(torch.tensor(self.edge1_mask_ori), self.edge_expand_num).to(device=self.device)

        self.task_prompt_embeddings_expand = self.task_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device)
        self.fix_prompt_embeddings_expand = self.fix_prompt_embeddings.float().expand(self.edge_expand_num, -1, -1).to(self.device)

        self.ms_B_edge_all = [
            expand_edges(self.ms_edges[i], self.edge_expand_num, self.ms_sequence_lengths[i]).to(self.device)
            for i in range(self.num_coarse_scales)
        ]
        self.ms_afc = [
            self.ms_allocation_tensors[i].unsqueeze(0).expand(self.edge_expand_num, -1, -1).to(self.device)
            for i in range(self.num_coarse_scales)
        ]

    def _pad_or_truncate_tokens(self, group_tokens, target_len):
        cur_len = group_tokens.shape[1]
        if cur_len == target_len:
            return group_tokens
        if cur_len > target_len:
            return group_tokens[:, :target_len]

        padding = torch.zeros(
            group_tokens.shape[0],
            target_len - cur_len,
            group_tokens.shape[2],
            dtype=group_tokens.dtype,
            device=group_tokens.device
        )
        return torch.cat([group_tokens, padding], dim=1)

    def _build_first_coarse_inputs(self, outputs):
        coarse_outputs = []
        for semantic_id in self.l_sequence:
            indices = np.where(self.sequence == semantic_id)[0]
            group_tokens = outputs[:, indices]
            if int(semantic_id) % 2 != 0:
                group_tokens = self._pad_or_truncate_tokens(group_tokens, self.len_s)
                group_repr = group_tokens.detach().clone().reshape(
                    self.edge_expand_num, self.len_s * self.d_model
                )
                group_repr = self.large_layer1(group_repr)
            else:
                group_tokens = self._pad_or_truncate_tokens(group_tokens, self.len_p)
                group_repr = group_tokens.detach().clone().reshape(
                    self.edge_expand_num, self.len_p * self.d_model
                )
                group_repr = self.large_layer0(group_repr)
            coarse_outputs.append(group_repr)

        return torch.stack(coarse_outputs, dim=1)

    def _build_multiscale_coarse_inputs(self, outputs):
        ms_inputs = []
        first_scale = self._build_first_coarse_inputs(outputs)
        ms_inputs.append(first_scale)

        for base_to_coarse in self.ms_base_to_coarse_tensors[1:]:
            batch_mapping = base_to_coarse.unsqueeze(0).expand(self.edge_expand_num, -1, -1).to(outputs.device)
            coarse_scale = torch.bmm(batch_mapping.transpose(1, 2), first_scale)
            ms_inputs.append(coarse_scale)
        return ms_inputs

    def _normalize_edge_weights_by_source(self, edge_weights, edge_index):
        if edge_weights.numel() == 0:
            return edge_weights

        source_nodes = edge_index[0].reshape(-1).to(edge_weights.device)
        normalizer = torch.zeros(
            int(source_nodes.max().item()) + 1,
            dtype=edge_weights.dtype,
            device=edge_weights.device
        )
        normalizer.index_add_(0, source_nodes, edge_weights)
        normalizer = torch.clamp(normalizer, min=1e-12)
        return edge_weights / normalizer[source_nodes]

    def _build_multiscale_edge_weights(self, ms_inputs):
        ms_edge_weights = []
        for scale_input, edge_index in zip(ms_inputs, self.ms_B_edge_all):
            edge_index = edge_index.to(scale_input.device)
            edge_weights = cosine_similarity_edges(scale_input, edge_index)
            edge_weights = self._normalize_edge_weights_by_source(edge_weights, edge_index)
            ms_edge_weights.append(edge_weights)
        return ms_edge_weights

    def forward(self, x, itr):
        B, L, M = x.shape
        if B != self.B or M != self.enc_in:
            self._update_batch_dependent_tensors(B, M)

        if self.revin_flag == 1:
            x = self.revin_layer(x, 'norm')
        else:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x /= stdev

        x = x.permute(0, 2, 1).contiguous()
        enc_out, pyramid_features = self.multiscale_embedding(x)

        if enc_out.shape[1] != self.patch_num:
            if enc_out.shape[1] < self.patch_num:
                padding = torch.zeros((enc_out.shape[0], self.patch_num - enc_out.shape[1], enc_out.shape[2]), device=enc_out.device, dtype=enc_out.dtype)
                enc_out = torch.cat([enc_out, padding], dim=1)
            else:
                enc_out = enc_out[:, :self.patch_num, :]

        outputs = []
        for i in range(self.split_len):
            begin = i * self.p_interval
            end = self.patch_num if i == (self.split_len - 1) else (i + 1) * self.p_interval
            if i == (self.split_len - 1):
                outputs.append(torch.cat([enc_out[:, begin:end]], dim=1))
            else:
                outputs.append(torch.cat([enc_out[:, begin:end], self.fix_prompt_embeddings_expand], dim=1))
        outputs.append(self.task_prompt_embeddings_expand)
        outputs = torch.cat(outputs, dim=1)

        max_node_index = outputs.shape[0] * outputs.shape[1] - 1
        if self.B_edge_all.max().item() > max_node_index:
            self.B_edge_all = torch.clamp(self.B_edge_all, 0, max_node_index)

        self.B_edge_weights = cosine_similarity_edges(outputs, self.B_edge_all)
        self.B_edge_weights_norm = norm_weight(self.B_edge_weights, self.edge1_mask)

        ms_inputs = self._build_multiscale_coarse_inputs(outputs)
        ms_edge_weight_all = self._build_multiscale_edge_weights(ms_inputs) if self.ms_dynamic_edge_weight else None

        if self.is_gpt:
            outputs = self.gpt2(
                inputs_embeds=outputs,
                edge_index_all=self.B_edge_all,
                edge_weight_all=self.B_edge_weights_norm,
                ms_inputs_embeds=ms_inputs,
                ms_edge_index_all=self.ms_B_edge_all,
                ms_edge_weight_all=ms_edge_weight_all,
                ms_afc=self.ms_afc,
                ms_l2s=self.ms_l2s,
                ms_w_l2s=self.ms_w_l2s,
            ).last_hidden_state

        outputs = outputs[:, :, :self.d_ff]
        outputs = torch.reshape(outputs, (-1, M, outputs.shape[-2], outputs.shape[-1]))
        outputs = outputs.permute(0, 1, 3, 2).contiguous()
        outputs = self.output_projection(outputs[:, :, :, -self.patch_num:])
        outputs = outputs.permute(0, 2, 1).contiguous()

        if self.revin_flag == 1:
            outputs = self.revin_layer(outputs, 'denorm')
        else:
            outputs = outputs * stdev
            outputs = outputs + means
        return outputs
