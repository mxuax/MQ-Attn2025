"""Paper-aligned windowed multi-item-query Transformer components.

Unlike the legacy S3 implementation, each query at timestep ``t`` is
constructed from a distinct item in ``[s_t, s_{t-1}, ..., s_{t-m+1}]``.
When that history is unavailable, a learnable dummy-item ID is used.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": lambda x: x * torch.sigmoid(x)}


class LayerNorm(nn.Module):
    """TensorFlow-style layer normalization used by the original S3Rec code."""

    def __init__(self, hidden_size, eps=1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        variance = (x - mean).pow(2).mean(-1, keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(variance + self.variance_epsilon) + self.bias


def build_window_query_ids(input_ids, num_queries, dummy_start):
    """Build MIQ source IDs with shape ``[B, T, Q]``.

    ``query_ids[..., 0]`` is the item at the current timestep. Query ``j>0``
    is the item ``j`` steps earlier. At a valid timestep with insufficient
    history it is replaced by dummy item ``dummy_start + j - 1``. Padding
    timesteps remain padding for every query, so they cannot create a signal.
    """

    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [B, T], got {tuple(input_ids.shape)}")
    if num_queries < 1:
        raise ValueError("num_queries must be at least one")

    batch_size, sequence_length = input_ids.shape
    positions = torch.arange(sequence_length, device=input_ids.device)
    query_ids = [input_ids]
    valid_current = input_ids.ne(0)

    for offset in range(1, num_queries):
        source_positions = (positions - offset).clamp_min(0)
        source_items = input_ids.index_select(1, source_positions)
        source_exists = positions.unsqueeze(0).ge(offset) & source_items.ne(0)
        dummy_id = dummy_start + offset - 1
        window_item = torch.where(source_exists, source_items, torch.full_like(source_items, dummy_id))
        query_ids.append(torch.where(valid_current, window_item, torch.zeros_like(window_item)))

    return torch.stack(query_ids, dim=-1).view(batch_size, sequence_length, num_queries)


def build_repeated_current_query_ids(input_ids, num_queries, dummy_start=None):
    """Copy the current item into every query slot (last-item multi-query control).

    Unlike ``build_window_query_ids``, earlier history is never used as a query
    source. ``dummy_start`` is unused and kept so call sites can share a
    signature with the window builder.
    """

    del dummy_start
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [B, T], got {tuple(input_ids.shape)}")
    if num_queries < 1:
        raise ValueError("num_queries must be at least one")
    return input_ids.unsqueeze(-1).expand(-1, -1, num_queries).contiguous()


class WindowedMIQSelfAttention(nn.Module):
    """Attention with paper-aligned item-window queries.

    Args:
        query_states: ``[B, T, Q, H]`` from distinct current/past/dummy items.
        key_value_states: ``[B, T, H]`` from the original sequence.
        attention_mask: additive mask broadcastable to ``[B, heads, T, T]``.

    Returns:
        ``(aggregated, contexts)`` where shapes are ``[B, T, H]`` and
        ``[B, T, Q, H]`` respectively.
    """

    def __init__(self, args):
        super().__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = args.hidden_size // args.num_attention_heads
        self.all_head_size = args.hidden_size
        self.num_queries = args.num_queries
        self.hidden_size = args.hidden_size

        self.query_list = nn.ModuleList(
            [nn.Linear(args.hidden_size, self.all_head_size) for _ in range(args.num_queries)]
        )
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        self.q_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.k_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.v_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.query_pos_emb = nn.Embedding(args.num_queries, args.hidden_size)
        self.out_proj = nn.Linear(args.hidden_size, args.hidden_size)

    def transpose_for_scores(self, x):
        shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*shape).permute(0, 2, 1, 3)

    def query_level_attention(self, query_contexts):
        """Aggregate ``[B, T, Q, H]`` query outputs through query attention."""

        batch_size, sequence_length, _, _ = query_contexts.shape
        query_positions = torch.arange(self.num_queries, device=query_contexts.device)
        query_positions = query_positions.view(1, 1, -1).expand(batch_size, sequence_length, -1)
        positioned_contexts = query_contexts + self.query_pos_emb(query_positions)

        queries = self.q_proj(positioned_contexts)
        keys = self.k_proj(positioned_contexts)
        values = self.v_proj(positioned_contexts)
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.hidden_size)
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(weights, values)

        # This mean is the legacy paper aggregation. It is intentionally kept
        # explicit so Phase 3 can replace it with learned query weighting.
        return self.out_proj(attended.mean(dim=-2))

    def forward(self, query_states, key_value_states, attention_mask):
        if query_states.shape[:3] != (
            key_value_states.shape[0],
            key_value_states.shape[1],
            self.num_queries,
        ):
            raise ValueError(
                "query_states must be [B, T, Q, H] aligned with key_value_states; "
                f"got {tuple(query_states.shape)} and {tuple(key_value_states.shape)}"
            )

        key_layer = self.transpose_for_scores(self.key(key_value_states))
        value_layer = self.transpose_for_scores(self.value(key_value_states))
        query_contexts = []

        for query_index, query_projection in enumerate(self.query_list):
            query_layer = self.transpose_for_scores(query_projection(query_states[:, :, query_index, :]))
            scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
            scores = scores / math.sqrt(self.attention_head_size)
            probabilities = self.attn_dropout(torch.softmax(scores + attention_mask, dim=-1))
            context = torch.matmul(probabilities, value_layer)
            context = context.permute(0, 2, 1, 3).contiguous()
            query_contexts.append(context.view(*context.size()[:-2], self.all_head_size))

        contexts = torch.stack(query_contexts, dim=-2)
        return self.query_level_attention(contexts), contexts


class Intermediate(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        self.activation = ACT2FN[args.hidden_act] if isinstance(args.hidden_act, str) else args.hidden_act
        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):
        hidden_states = self.dense_2(self.activation(self.dense_1(input_tensor)))
        return self.LayerNorm(self.dropout(hidden_states) + input_tensor)


class WindowedMIQLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.attention = WindowedMIQSelfAttention(args)
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, query_states, attention_mask):
        aggregated_context, next_query_states = self.attention(query_states, hidden_states, attention_mask)
        hidden_states = self.LayerNorm(self.out_dropout(self.dense(aggregated_context)) + hidden_states)
        return self.intermediate(hidden_states), next_query_states


class WindowedMIQEncoder(nn.Module):
    """Stacked encoder that preserves separate query states between layers."""

    def __init__(self, args):
        super().__init__()
        layer = WindowedMIQLayer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(
        self,
        hidden_states,
        query_states,
        attention_mask,
        output_all_encoded_layers=True,
        return_query_states=False,
    ):
        """Encode sequence states and optionally expose final query contexts.

        ``query_states`` after the final layer are the final per-query
        attention contexts with shape ``[B, T, Q, H]``. The optional return
        path is inference-only diagnostics; default behaviour is unchanged.
        """
        encoded_layers = []
        for layer_module in self.layer:
            hidden_states, query_states = layer_module(hidden_states, query_states, attention_mask)
            if output_all_encoded_layers:
                encoded_layers.append(hidden_states)
        if not output_all_encoded_layers:
            encoded_layers.append(hidden_states)
        return (encoded_layers, query_states) if return_query_states else encoded_layers
