import numpy as np
import torch
import torch.nn as nn

from typing import Optional, Tuple, Union, List
from transformers.models.gpt2.modeling_gpt2 import *
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from torch_geometric.nn import GCNConv


def initial_scale_weight_logits(num_scales, base_weight=0.8, extra_decay=0.5):
    """Return logits whose softmax favours the base scale and decays thereafter."""
    if num_scales <= 0:
        return torch.empty(0, dtype=torch.float32)
    if num_scales == 1:
        return torch.zeros(1, dtype=torch.float32)
    if not 0.0 < base_weight < 1.0:
        raise ValueError('base_weight must be in (0, 1) when multiple scales are active.')
    if not 0.0 < extra_decay < 1.0:
        raise ValueError('extra_decay must be in (0, 1) for strictly decreasing extra scales.')

    extra_profile = torch.pow(
        torch.tensor(float(extra_decay), dtype=torch.float32),
        torch.arange(num_scales - 1, dtype=torch.float32),
    )
    extra_weights = (1.0 - float(base_weight)) * extra_profile / extra_profile.sum()
    scale_weights = torch.cat([
        torch.tensor([float(base_weight)], dtype=torch.float32),
        extra_weights,
    ])
    return torch.log(scale_weights.clamp_min(torch.finfo(torch.float32).tiny))


class GPT2withGNN(GPT2Model):
    """
    A1版本：在原始 fine graph 基础上，将单个 coarse graph 扩展为多尺度 coarse graph 列表。
    保持原有接口风格，尽量减少对工程其他部分的影响。
    """
    def __init__(self, config, args):
        super().__init__(config)
        self.n_layer = config.n_layer

        # fine graph
        self.gnn_layer = GCNConv(config.hidden_size, config.hidden_size, bias=True)

        # multi-scale coarse graphs
        raw_factors = getattr(args, 'multiscale_factors', [1.0, 0.5, 0.25])
        graph_factors = [1.0]
        for factor in raw_factors:
            factor = float(factor)
            if factor < 1.0 and factor not in graph_factors:
                graph_factors.append(factor)
        self.num_graph_scales = len(graph_factors)
        self.num_coarse_scales = self.num_graph_scales
        self.gnn_layer_ms = nn.ModuleList([
            GCNConv(config.hidden_size, config.hidden_size, bias=True)
            for _ in range(self.num_coarse_scales)
        ])

        ms_fusion_dropout = float(getattr(args, 'ms_fusion_dropout', 0.05))
        ms_extra_scale_init = float(getattr(args, 'ms_extra_scale_init', 0.005))
        ms_base_scale_weight = float(getattr(args, 'ms_base_scale_weight', 0.8))
        ms_extra_scale_decay = float(getattr(args, 'ms_extra_scale_decay', 0.5))
        gnn_residual_init = float(getattr(args, 'gnn_residual_init', 0.1))
        self.gnn_norm_fine = nn.LayerNorm(config.hidden_size)
        self.gnn_norm_ms = nn.ModuleList([
            nn.LayerNorm(config.hidden_size)
            for _ in range(self.num_coarse_scales)
        ])
        self.gnn_fine_gate = nn.Parameter(torch.tensor(gnn_residual_init, dtype=torch.float32))
        self.ms_residual_gates = nn.ParameterList([
            nn.Parameter(torch.tensor(
                gnn_residual_init
                if scale_idx == 0
                else ms_extra_scale_init * (ms_extra_scale_decay ** (scale_idx - 1)),
                dtype=torch.float32,
            ))
            for scale_idx in range(self.num_coarse_scales)
        ])
        self.ms_fusion_logits = nn.Parameter(initial_scale_weight_logits(
            self.num_coarse_scales,
            base_weight=ms_base_scale_weight,
            extra_decay=ms_extra_scale_decay,
        ))
        self.ms_fusion_gate = nn.Parameter(torch.tensor(gnn_residual_init, dtype=torch.float32))
        self.ms_fusion_dropout = nn.Dropout(ms_fusion_dropout)
        self.ms_scale_embeddings = nn.Parameter(torch.zeros(self.num_coarse_scales, config.hidden_size))

        self.gnn_layer_index = args.gnn_layer_index
        self.l_gnn_layer_index = args.l_gnn_layer_index

        self.d_model = args.d_model
        self.d_l_comp = args.d_l_comp

    def _apply_single_graph_gnn(self, hidden_states, gnn_layer, edge_index, edge_weight=None,
                                norm_layer=None, gate=None, residual=False):
        if edge_index is None:
            return hidden_states
        edge_index = edge_index.to(hidden_states.device)
        if edge_weight is not None:
            edge_weight = edge_weight.to(hidden_states.device)
        orig_size = hidden_states.size()
        gnn_input = hidden_states.view(-1, self.embed_dim)
        gnn_output = gnn_layer(gnn_input, edge_index=edge_index, edge_weight=edge_weight)
        gnn_output = gnn_output.view(*orig_size)
        if not residual or norm_layer is None or gate is None:
            return gnn_output
        return hidden_states + torch.tanh(gate) * self.ms_fusion_dropout(norm_layer(gnn_output))

    def _fuse_multiscale_to_fine(self, hidden_states, ms_hidden_states, ms_afc, ms_l2s, ms_w_l2s):
        if not ms_hidden_states or not ms_afc or not ms_l2s or not ms_w_l2s:
            return hidden_states

        active_scales = min(len(ms_hidden_states), len(ms_afc), len(ms_l2s), len(ms_w_l2s), len(self.ms_fusion_logits))
        if active_scales == 0:
            return hidden_states

        scale_weights = torch.softmax(self.ms_fusion_logits[:active_scales], dim=0).to(hidden_states.device)
        fused_update = None
        for scale_idx in range(active_scales):
            scale_hidden = ms_hidden_states[scale_idx]
            if scale_hidden is None:
                continue
            l_hidden_states_compress = scale_hidden[..., :self.d_l_comp]
            fusion_weight = ms_w_l2s[scale_idx].to(hidden_states.device)
            projection = ms_l2s[scale_idx].to(hidden_states.device)
            mapping = ms_afc[scale_idx].to(hidden_states.device)
            scale_update = scale_weights[scale_idx] * fusion_weight * projection(
                torch.bmm(mapping, l_hidden_states_compress)
            )
            fused_update = scale_update if fused_update is None else fused_update + scale_update

        if fused_update is None:
            return hidden_states
        return hidden_states + torch.tanh(self.ms_fusion_gate) * self.ms_fusion_dropout(fused_update)

    def _apply_multiscale_gnn(self, ms_hidden_states, ms_edge_index_all, ms_edge_weight_all):
        if not ms_hidden_states:
            return ms_hidden_states

        updated_ms_hidden_states = []
        for scale_idx, scale_hidden in enumerate(ms_hidden_states):
            if scale_idx >= len(ms_edge_index_all):
                updated_ms_hidden_states.append(scale_hidden)
                continue

            gnn_layer = self.gnn_layer_ms[min(scale_idx, len(self.gnn_layer_ms) - 1)]
            edge_index = ms_edge_index_all[scale_idx]
            edge_weight = None
            if ms_edge_weight_all is not None and scale_idx < len(ms_edge_weight_all):
                edge_weight = ms_edge_weight_all[scale_idx]
            norm_layer = self.gnn_norm_ms[min(scale_idx, len(self.gnn_norm_ms) - 1)]
            residual_gate = self.ms_residual_gates[min(scale_idx, len(self.ms_residual_gates) - 1)]
            scale_hidden = self._apply_single_graph_gnn(
                scale_hidden, gnn_layer, edge_index, edge_weight, norm_layer, residual_gate, True
            )
            updated_ms_hidden_states.append(scale_hidden)
        return updated_ms_hidden_states

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        l_inputs_embeds: Optional[torch.FloatTensor] = None,  # backward-compatible
        ms_inputs_embeds: Optional[List[torch.FloatTensor]] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        edge_index_all=None,
        edge_weight_all=None,
        edge_index_all_l=None,      # backward-compatible
        edge_weight_all_l=None,
        ms_edge_index_all=None,
        ms_edge_weight_all=None,
        large_flag=0,
        odd_indices=None,
        even_indices=None,
        edge_expand_num=None,
        large_layer1=None,
        large_layer0=None,
        maxof_l_sequence=None,
        afc=None,                   # backward-compatible
        ms_afc=None,
        l2s=None,                   # backward-compatible
        ms_l2s=None,
        len_s=None,
        len_p=None,
        w_l2s=None,                 # backward-compatible
        ms_w_l2s=None
    ) -> Union[Tuple, BaseModelOutputWithPastAndCrossAttentions]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            self.warn_if_padding_and_no_attention_mask(input_ids, attention_mask)
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
            batch_size = input_ids.shape[0]
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            batch_size = inputs_embeds.shape[0]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # backward-compatible adaptation
        if ms_inputs_embeds is None and l_inputs_embeds is not None:
            ms_inputs_embeds = [l_inputs_embeds]
        if ms_edge_index_all is None and edge_index_all_l is not None:
            ms_edge_index_all = [edge_index_all_l]
        if ms_afc is None and afc is not None:
            ms_afc = [afc]
        if ms_l2s is None and l2s is not None:
            ms_l2s = [l2s] if not isinstance(l2s, nn.ModuleList) else list(l2s)
        if ms_w_l2s is None and w_l2s is not None:
            ms_w_l2s = [w_l2s] if not isinstance(w_l2s, (list, tuple, nn.ParameterList)) else list(w_l2s)

        ms_inputs_embeds = ms_inputs_embeds or []
        ms_edge_index_all = ms_edge_index_all or []
        ms_afc = ms_afc or []
        ms_l2s = list(ms_l2s) if ms_l2s is not None else []
        ms_w_l2s = list(ms_w_l2s) if ms_w_l2s is not None else []

        if token_type_ids is not None:
            token_type_ids = token_type_ids.view(-1, input_shape[-1])

        if past_key_values is None:
            past_length = 0
            past_key_values = tuple([None] * len(self.h))
        else:
            past_length = past_key_values[0][0].size(-2)

        if position_ids is None:
            position_ids = torch.arange(past_length, input_shape[-1] + past_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0)

        if attention_mask is not None:
            if batch_size <= 0:
                raise ValueError("batch_size has to be defined and > 0")
            attention_mask = attention_mask.view(batch_size, -1)
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = attention_mask.to(dtype=self.dtype)
            attention_mask = (1.0 - attention_mask) * torch.finfo(self.dtype).min

        if self.config.add_cross_attention and encoder_hidden_states is not None:
            encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_attention_mask = self.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_attention_mask = None

        head_mask = self.get_head_mask(head_mask, self.config.n_layer)

        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds

        if token_type_ids is not None:
            token_type_embeds = self.wte(token_type_ids)
            hidden_states = hidden_states + token_type_embeds

        ms_hidden_states = []
        for scale_idx, ms_embed in enumerate(ms_inputs_embeds):
            ms_input_shape = ms_embed.size()[:-1]
            ms_position_ids = torch.arange(
                past_length, ms_input_shape[-1] + past_length, dtype=torch.long, device=device
            ).unsqueeze(0)
            ms_position_embeds = self.wpe(ms_position_ids)
            scale_embed = self.ms_scale_embeddings[
                min(scale_idx, self.ms_scale_embeddings.shape[0] - 1)
            ].view(1, 1, -1).to(device)
            ms_hidden_states.append(ms_embed + ms_position_embeds + scale_embed)

        hidden_states = self.drop(hidden_states)
        ms_hidden_states = [self.drop(h) for h in ms_hidden_states]

        output_shape = (-1,) + input_shape[1:] + (hidden_states.size(-1),)

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        presents = () if use_cache else None
        all_self_attentions = () if output_attentions else None
        all_cross_attentions = () if output_attentions and self.config.add_cross_attention else None
        all_hidden_states = () if output_hidden_states else None

        for i, (block, layer_past) in enumerate(zip(self.h, past_key_values)):
            if i in self.gnn_layer_index:
                hidden_states = self._apply_single_graph_gnn(
                    hidden_states, self.gnn_layer, edge_index_all, edge_weight_all,
                    self.gnn_norm_fine, self.gnn_fine_gate, True
                )

            if i in self.l_gnn_layer_index and len(ms_hidden_states) > 0:
                ms_hidden_states = self._apply_multiscale_gnn(
                    ms_hidden_states, ms_edge_index_all, ms_edge_weight_all
                )
                hidden_states = self._fuse_multiscale_to_fine(
                    hidden_states, ms_hidden_states, ms_afc, ms_l2s, ms_w_l2s
                )

            if self.model_parallel:
                torch.cuda.set_device(hidden_states.device)
                if layer_past is not None:
                    layer_past = tuple(past_state.to(hidden_states.device) for past_state in layer_past)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(hidden_states.device)
                if isinstance(head_mask, torch.Tensor):
                    head_mask = head_mask.to(hidden_states.device)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            if self.gradient_checkpointing and self.training:
                outputs = self._gradient_checkpointing_func(
                    block.__call__,
                    hidden_states,
                    None,
                    attention_mask,
                    head_mask[i],
                    encoder_hidden_states,
                    encoder_attention_mask,
                    use_cache,
                    output_attentions,
                )
                # 多尺度分支在gradient_checkpointing下保持上一轮状态，不额外执行block
                outputs_ms = []
                for scale_hidden in ms_hidden_states:
                    outputs_ms.append(self._gradient_checkpointing_func(
                        block.__call__,
                        scale_hidden,
                        None,
                        attention_mask,
                        head_mask[i],
                        encoder_hidden_states,
                        encoder_attention_mask,
                        use_cache,
                        output_attentions,
                    ))
            else:
                outputs = block(
                    hidden_states,
                    layer_past=layer_past,
                    attention_mask=attention_mask,
                    head_mask=head_mask[i],
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                )
                outputs_ms = []
                for scale_hidden in ms_hidden_states:
                    outputs_ms.append(block(
                        scale_hidden,
                        layer_past=layer_past,
                        attention_mask=attention_mask,
                        head_mask=head_mask[i],
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                    ))

            hidden_states = outputs[0]
            if len(ms_hidden_states) > 0:
                ms_hidden_states = [out[0] for out in outputs_ms]

            if use_cache is True:
                presents = presents + (outputs[1],)

            if output_attentions:
                all_self_attentions = all_self_attentions + (outputs[2 if use_cache else 1],)
                if self.config.add_cross_attention:
                    all_cross_attentions = all_cross_attentions + (outputs[3 if use_cache else 2],)

            if self.model_parallel:
                for k, v in self.device_map.items():
                    if i == v[-1] and "cuda:" + str(k) != self.last_device:
                        hidden_states = hidden_states.to("cuda:" + str(k + 1))

        if len(self.h) in self.gnn_layer_index:
            hidden_states = self._apply_single_graph_gnn(
                hidden_states, self.gnn_layer, edge_index_all, edge_weight_all,
                self.gnn_norm_fine, self.gnn_fine_gate, True
            )

        if len(self.h) in self.l_gnn_layer_index and len(ms_hidden_states) > 0:
            ms_hidden_states = self._apply_multiscale_gnn(
                ms_hidden_states, ms_edge_index_all, ms_edge_weight_all
            )
            hidden_states = self._fuse_multiscale_to_fine(hidden_states, ms_hidden_states, ms_afc, ms_l2s, ms_w_l2s)

        hidden_states = self.ln_f(hidden_states)
        hidden_states = hidden_states.view(output_shape)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, presents, all_hidden_states, all_self_attentions, all_cross_attentions]
                if v is not None
            )

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=presents,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            cross_attentions=all_cross_attentions,
        )


# ===== 辅助函数 =====
def build_edges(array):
    even_values = [x for x in set(array) if x % 2 == 0]
    even_last_indices = {x: np.max(np.where(array == x)[0]) for x in even_values}
    even_first_indices = {x: np.min(np.where(array == x)[0]) for x in even_values}

    odd_values = [x for x in set(array) if x % 2 != 0]
    odd_indices = {x: np.where(array == x)[0] for x in odd_values}

    edges1 = []
    edges2 = []
    edges1_idx_list = []
    edge1_mask = 0

    for even in sorted(even_values):
        for odd in odd_values:
            if odd < even:
                for odd_index in odd_indices[odd]:
                    edges1.append((odd_index, even_first_indices[even]))
                    edges1_idx_list.append(edge1_mask)
        edge1_mask += 1

        if even < max(even_values):
            next_odd = even + 1
            if next_odd in odd_indices:
                for next_odd_index in odd_indices[next_odd]:
                    edges1.append((even_last_indices[even], next_odd_index))
                    edges1_idx_list.append(edge1_mask)
        edge1_mask += 1

    edges1 = np.array(edges1, dtype=np.int64)
    edges2 = np.array(edges2, dtype=np.int64)
    return edges1, edges2, edges1_idx_list


def construct_sequence(L_p, L_fix_prompt, s, L_t):
    p_data = np.ones(L_p)
    f_data = np.ones(L_fix_prompt)
    t_data = np.ones(L_t)

    interval = L_p // s
    result = np.array([])
    idx = 1

    for i in range(s):
        begin = i * interval
        end = L_p if i == (s - 1) else (i + 1) * interval
        result = np.concatenate((result, p_data[begin:end] * idx))
        idx += 1
        if i != (s - 1):
            result = np.concatenate((result, f_data * idx))
            idx += 1

    result = np.concatenate((result, t_data * idx))
    return result


def expand_mask(mask, B):
    max_val = mask.max()
    offsets = torch.arange(0, B) * (max_val + 1)
    batch_masks = mask + offsets.unsqueeze(1)
    return batch_masks.view(-1)


def expand_edges(edge_all, B, N):
    expanded_edges = edge_all.unsqueeze(0).repeat(B, 1, 1)
    offsets = torch.arange(B) * N
    offsets = offsets[:, None, None]
    expanded_edges += offsets
    expanded_edges = expanded_edges.permute(1, 0, 2).contiguous().reshape(2, -1)
    return expanded_edges


def cosine_similarity_edges(input, B_edge_all):
    B, V, D = input.shape
    start_indices = B_edge_all[0, :].reshape(-1)
    end_indices = B_edge_all[1, :].reshape(-1)
    flat_input = input.reshape(-1, D)
    start_features = flat_input[start_indices]
    end_features = flat_input[end_indices]
    start_features = torch.nn.functional.normalize(start_features, p=2, dim=1)
    end_features = torch.nn.functional.normalize(end_features, p=2, dim=1)
    cosine_sim = torch.sum(start_features * end_features, dim=1) + 1
    return cosine_sim


def norm_weight(edge_weights, mask):
    sums = torch.zeros(mask.max().item() + 1, device=edge_weights.device)
    sums.index_add_(0, mask, edge_weights)
    normalized_weights = edge_weights / sums[mask]
    return normalized_weights


def build_chain_edges(num_nodes):
    """为更高层 coarse graph 构建最小改动版本的链式双向边。"""
    if num_nodes <= 1:
        edges = np.array([[0, 0]], dtype=np.int64)
        mask = [0]
        return edges, np.empty((0, 2), dtype=np.int64), mask

    edges = []
    mask = []
    for i in range(num_nodes - 1):
        edges.append((i, i + 1))
        mask.append(i)
        edges.append((i + 1, i))
        mask.append(i)
    return np.array(edges, dtype=np.int64), np.empty((0, 2), dtype=np.int64), mask
