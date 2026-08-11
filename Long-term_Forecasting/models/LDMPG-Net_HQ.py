"""Long-horizon LDMPG-Net variant with token-aware horizon-query readout.

This module intentionally reuses the existing ``LDMPG-Net`` encoder and
changes only the readout path:

1. data and prompt hidden states are selected with explicit semantic indices;
2. prompt states are pooled into one gated context token;
3. future-position queries cross-attend to all data states and the gated prompt
   context instead of flattening the final ``patch_num`` sequence positions.

Keeping the encoder inherited makes this model directly comparable with the
existing long-term forecasting experiments.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from importlib import import_module

LDMPG_Net = import_module('models.LDMPG-Net').LDMPG_Net
from models.utils.LLMwithGNN import (
    cosine_similarity_edges,
    norm_weight,
)


class HorizonCrossAttentionBlock(nn.Module):
    """Cross-attention plus a feed-forward residual block.

    Query self-attention is deliberately omitted. Its quadratic cost in the
    forecast length is unnecessary for horizons up to 720; learned relative
    queries and future calendar features already distinguish forecast steps.
    """

    def __init__(self, decoder_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(decoder_dim)
        self.memory_norm = nn.LayerNorm(decoder_dim)
        self.cross_attention = nn.MultiheadAttention(
            decoder_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(decoder_dim)
        self.ff = nn.Sequential(
            nn.Linear(decoder_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, decoder_dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries, memory):
        normalized_queries = self.query_norm(queries)
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.cross_attention(
            normalized_queries,
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        queries = queries + self.attention_dropout(attended)
        return queries + self.ff(self.ff_norm(queries))


class PromptAwareHorizonQueryDecoder(nn.Module):
    """Decode every future step from data tokens plus gated prompt context."""

    def __init__(
        self,
        input_dim,
        decoder_dim,
        num_heads,
        num_layers,
        ff_dim,
        pred_len,
        time_feature_dim,
        use_time_features,
        prompt_gate_init,
        dropout,
        output_dropout,
    ):
        super().__init__()
        self.pred_len = int(pred_len)
        self.decoder_dim = int(decoder_dim)
        self.time_feature_dim = int(time_feature_dim)
        self.use_time_features = bool(use_time_features)

        self.data_projection = nn.Sequential(
            nn.Linear(input_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
        )
        self.prompt_projection = nn.Sequential(
            nn.Linear(input_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
        )

        self.prompt_pool_query = nn.Parameter(torch.empty(1, 1, decoder_dim))
        self.prompt_attention = nn.MultiheadAttention(
            decoder_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.prompt_context_norm = nn.LayerNorm(decoder_dim)
        prompt_gate_logit = math.log(prompt_gate_init / (1.0 - prompt_gate_init))
        self.prompt_gate_logit = nn.Parameter(
            torch.tensor(prompt_gate_logit, dtype=torch.float32)
        )

        self.relative_horizon_queries = nn.Parameter(
            torch.empty(1, self.pred_len, decoder_dim)
        )
        self.time_projection = (
            nn.Linear(self.time_feature_dim, decoder_dim)
            if self.use_time_features
            else None
        )
        self.query_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            HorizonCrossAttentionBlock(
                decoder_dim=decoder_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(decoder_dim)
        self.output_dropout = nn.Dropout(output_dropout)
        self.output_projection = nn.Linear(decoder_dim, 1)

        nn.init.trunc_normal_(self.prompt_pool_query, std=0.02)
        nn.init.trunc_normal_(self.relative_horizon_queries, std=0.02)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    @property
    def prompt_gate(self):
        return torch.sigmoid(self.prompt_gate_logit)

    def _future_queries(self, future_marks, batch_size, num_variables):
        queries = self.relative_horizon_queries.expand(batch_size, -1, -1)

        if self.use_time_features:
            if future_marks is None:
                raise ValueError(
                    'LDMPG-Net_HQ requires batch_y_mark when '
                    '--hq_use_time_marks=1.'
                )
            if future_marks.ndim != 3:
                raise ValueError(
                    'batch_y_mark must have shape [batch, time, features]; '
                    'received {}.'.format(tuple(future_marks.shape))
                )
            if future_marks.shape[0] != batch_size:
                raise ValueError(
                    'batch_y_mark batch size {} does not match input batch size {}.'
                    .format(future_marks.shape[0], batch_size)
                )
            if future_marks.shape[1] < self.pred_len:
                raise ValueError(
                    'batch_y_mark contains {} steps but pred_len={}.'
                    .format(future_marks.shape[1], self.pred_len)
                )
            if future_marks.shape[2] != self.time_feature_dim:
                raise ValueError(
                    'batch_y_mark feature dimension {} does not match '
                    '--hq_time_dim={}.'
                    .format(future_marks.shape[2], self.time_feature_dim)
                )

            future_marks = future_marks[:, -self.pred_len:, :]
            future_marks = future_marks.to(
                device=queries.device,
                dtype=queries.dtype,
            )
            queries = queries + self.time_projection(future_marks)

        queries = self.query_dropout(queries)
        queries = queries.unsqueeze(1).expand(
            batch_size,
            num_variables,
            self.pred_len,
            self.decoder_dim,
        )
        return queries.reshape(
            batch_size * num_variables,
            self.pred_len,
            self.decoder_dim,
        )

    def forward(
        self,
        data_states,
        prompt_states,
        batch_size,
        num_variables,
        future_marks=None,
    ):
        expected_flat_batch = batch_size * num_variables
        if data_states.shape[0] != expected_flat_batch:
            raise ValueError(
                'Flattened data-token batch {} does not equal B*M={}.'
                .format(data_states.shape[0], expected_flat_batch)
            )
        if data_states.shape[1] == 0:
            raise ValueError('At least one data token is required by the decoder.')

        data_memory = self.data_projection(data_states)

        # Prompt tokens never replace data positions. They are summarized into
        # exactly one separately gated context token appended to data memory.
        if prompt_states.shape[1] > 0:
            prompt_memory = self.prompt_projection(prompt_states)
            pool_query = self.prompt_pool_query.expand(
                expected_flat_batch, -1, -1
            )
            prompt_context, _ = self.prompt_attention(
                pool_query,
                prompt_memory,
                prompt_memory,
                need_weights=False,
            )
            prompt_context = self.prompt_context_norm(prompt_context)
            prompt_context = self.prompt_gate * prompt_context
            memory = torch.cat([data_memory, prompt_context], dim=1)
        else:
            memory = data_memory

        queries = self._future_queries(
            future_marks=future_marks,
            batch_size=batch_size,
            num_variables=num_variables,
        )
        for layer in self.layers:
            queries = layer(queries, memory)

        predictions = self.output_projection(
            self.output_dropout(self.final_norm(queries))
        ).squeeze(-1)
        predictions = predictions.reshape(
            batch_size, num_variables, self.pred_len
        )
        return predictions.permute(0, 2, 1).contiguous()


class LDMPG_Net_HQ(LDMPG_Net):
    """LDMPG-Net encoder with separated token readout and HQ decoder."""

    requires_temporal_marks = True

    def __init__(self, configs, device):
        super().__init__(configs, device)

        data_token_indices = np.where(self.sequence % 2 != 0)[0]
        prompt_token_indices = np.where(self.sequence % 2 == 0)[0]
        if len(data_token_indices) != self.patch_num:
            raise RuntimeError(
                'Expected {} data-token positions but constructed {}.'
                .format(self.patch_num, len(data_token_indices))
            )
        if len(prompt_token_indices) == 0:
            raise RuntimeError('The prompted FSCA sequence contains no prompt tokens.')

        self.register_buffer(
            'data_token_indices',
            torch.as_tensor(data_token_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'prompt_token_indices',
            torch.as_tensor(prompt_token_indices, dtype=torch.long),
            persistent=False,
        )

        # Remove the inherited flatten head so it cannot accidentally receive
        # the mixed tail of data and task-prompt states.
        del self.output_projection
        self.horizon_decoder = PromptAwareHorizonQueryDecoder(
            input_dim=self.d_ff,
            decoder_dim=configs.hq_decoder_dim,
            num_heads=configs.hq_heads,
            num_layers=configs.hq_layers,
            ff_dim=configs.hq_ff_dim,
            pred_len=configs.pred_len,
            time_feature_dim=configs.hq_time_dim,
            use_time_features=bool(configs.hq_use_time_marks),
            prompt_gate_init=configs.hq_prompt_gate_init,
            dropout=configs.hq_dropout,
            output_dropout=configs.out_dropout,
        ).to(self.device)

        print(
            'LDMPG-Net_HQ readout: data_tokens={}, prompt_tokens={}, '
            'decoder_dim={}, heads={}, layers={}, ff_dim={}, time_dim={}, '
            'use_time_marks={}, prompt_gate_init={}'.format(
                len(data_token_indices),
                len(prompt_token_indices),
                configs.hq_decoder_dim,
                configs.hq_heads,
                configs.hq_layers,
                configs.hq_ff_dim,
                configs.hq_time_dim,
                bool(configs.hq_use_time_marks),
                configs.hq_prompt_gate_init,
            )
        )

    def forward(
        self,
        x,
        itr,
        batch_x_mark=None,
        batch_y_mark=None,
    ):
        del itr, batch_x_mark
        batch_size, _, num_variables = x.shape
        if batch_size != self.B or num_variables != self.enc_in:
            self._update_batch_dependent_tensors(batch_size, num_variables)

        if self.revin_flag == 1:
            x = self.revin_layer(x, 'norm')
            means = None
            stdev = None
        else:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5
            ).detach()
            x = x / stdev

        x = x.permute(0, 2, 1).contiguous()
        enc_out, _ = self.multiscale_embedding(x)

        if enc_out.shape[1] != self.patch_num:
            if enc_out.shape[1] < self.patch_num:
                padding = torch.zeros(
                    (
                        enc_out.shape[0],
                        self.patch_num - enc_out.shape[1],
                        enc_out.shape[2],
                    ),
                    device=enc_out.device,
                    dtype=enc_out.dtype,
                )
                enc_out = torch.cat([enc_out, padding], dim=1)
            else:
                enc_out = enc_out[:, :self.patch_num, :]

        prompted_segments = []
        for segment_index in range(self.split_len):
            begin = segment_index * self.p_interval
            end = (
                self.patch_num
                if segment_index == self.split_len - 1
                else (segment_index + 1) * self.p_interval
            )
            if segment_index == self.split_len - 1:
                prompted_segments.append(enc_out[:, begin:end])
            else:
                prompted_segments.append(torch.cat([
                    enc_out[:, begin:end],
                    self.fix_prompt_embeddings_expand,
                ], dim=1))
        prompted_segments.append(self.task_prompt_embeddings_expand)
        token_states = torch.cat(prompted_segments, dim=1)

        max_node_index = token_states.shape[0] * token_states.shape[1] - 1
        if self.B_edge_all.max().item() > max_node_index:
            self.B_edge_all = torch.clamp(
                self.B_edge_all, 0, max_node_index
            )

        self.B_edge_weights = cosine_similarity_edges(
            token_states, self.B_edge_all
        )
        self.B_edge_weights_norm = norm_weight(
            self.B_edge_weights, self.edge1_mask
        )

        ms_inputs = self._build_multiscale_coarse_inputs(token_states)
        ms_edge_weight_all = (
            self._build_multiscale_edge_weights(ms_inputs)
            if self.ms_dynamic_edge_weight
            else None
        )

        if self.is_gpt:
            token_states = self.gpt2(
                inputs_embeds=token_states,
                edge_index_all=self.B_edge_all,
                edge_weight_all=self.B_edge_weights_norm,
                ms_inputs_embeds=ms_inputs,
                ms_edge_index_all=self.ms_B_edge_all,
                ms_edge_weight_all=ms_edge_weight_all,
                ms_afc=self.ms_afc,
                ms_l2s=self.ms_l2s,
                ms_w_l2s=self.ms_w_l2s,
            ).last_hidden_state

        token_states = token_states[:, :, :self.d_ff]
        data_states = torch.index_select(
            token_states, 1, self.data_token_indices
        )
        prompt_states = torch.index_select(
            token_states, 1, self.prompt_token_indices
        )

        outputs = self.horizon_decoder(
            data_states=data_states,
            prompt_states=prompt_states,
            batch_size=batch_size,
            num_variables=num_variables,
            future_marks=batch_y_mark,
        )

        if self.revin_flag == 1:
            outputs = self.revin_layer(outputs, 'denorm')
        else:
            outputs = outputs * stdev
            outputs = outputs + means
        return outputs
