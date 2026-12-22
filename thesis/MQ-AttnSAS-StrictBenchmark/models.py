"""Item-only sequential baselines for the strict S3 dataset suite.

SASRec matches the S3 Transformer backbone used by q1 finetuning, without
attribute embeddings or SSL pretraining. SAS+WindowedMIQ reuses the paper-
aligned query construction from MQ-AttnS3-WindowedMIQ. GRU4Rec and SRGNN are
item-only RecBole-style implementations with a shared ``finetune()`` API.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.init import xavier_normal_, xavier_uniform_

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(WORKSPACE / "MQ-AttnS3"),
    str(WORKSPACE / "MQ-AttnS3-WindowedMIQ"),
]

from miq_modules import WindowedMIQEncoder, build_repeated_current_query_ids, build_window_query_ids
from modules import Encoder, LayerNorm


def init_transformer_weights(module, initializer_range=0.02):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=initializer_range)
    elif isinstance(module, LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()


def causal_attention_mask(input_ids, dtype):
    attention_mask = (input_ids > 0).to(dtype)
    extended = attention_mask.unsqueeze(1).unsqueeze(2)
    sequence_length = attention_mask.size(-1)
    subsequent = torch.triu(torch.ones((1, sequence_length, sequence_length), device=input_ids.device), diagonal=1)
    subsequent = (subsequent == 0).unsqueeze(1).to(dtype)
    extended = extended * subsequent
    return (1.0 - extended) * -10000.0


class SASRec(nn.Module):
    """Vanilla SASRec / S3 q1 backbone without pretraining or attributes."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.apply(lambda module: init_transformer_weights(module, args.initializer_range))
        self.item_embeddings.weight.data[0].zero_()

    def add_position_embedding(self, sequence):
        position_ids = torch.arange(sequence.size(1), dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        embeddings = self.item_embeddings(sequence) + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(embeddings))

    def finetune(self, input_ids):
        encoded = self.item_encoder(
            self.add_position_embedding(input_ids),
            causal_attention_mask(input_ids, next(self.parameters()).dtype),
            output_all_encoded_layers=True,
        )
        return encoded[-1]


class SASRecWindowedMIQ(nn.Module):
    """SASRec with paper-aligned historical-item Windowed MIQ queries."""

    def __init__(self, args):
        super().__init__()
        if args.num_queries < 2:
            raise ValueError("SAS+MIQ requires num_queries >= 2; use SASRec for one query.")
        self.args = args
        self.base_item_size = args.item_size
        self.dummy_start = args.item_size
        self.item_embeddings = nn.Embedding(
            args.item_size + args.num_queries - 1,
            args.hidden_size,
            padding_idx=0,
        )
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = WindowedMIQEncoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.apply(lambda module: init_transformer_weights(module, args.initializer_range))
        self.item_embeddings.weight.data[0].zero_()
        self.query_construction = getattr(args, "query_construction", "window")

    def add_position_embedding(self, sequence):
        position_ids = torch.arange(sequence.size(1), dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        embeddings = self.item_embeddings(sequence) + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(embeddings))

    def build_query_states(self, input_ids):
        builder = (
            build_repeated_current_query_ids
            if getattr(self, "query_construction", "window") == "repeat_current"
            else build_window_query_ids
        )
        query_ids = builder(input_ids, self.args.num_queries, self.dummy_start)
        positions = torch.arange(input_ids.size(1), device=input_ids.device).view(1, input_ids.size(1), 1)
        positions = positions.expand(input_ids.size(0), -1, self.args.num_queries)
        query_states = self.item_embeddings(query_ids) + self.position_embeddings(positions)
        return self.dropout(self.LayerNorm(query_states))

    def finetune(self, input_ids):
        padding_mask = (input_ids == 0).to(dtype=next(self.parameters()).dtype) * -10000.0
        sequence_length = input_ids.size(1)
        causal_mask = torch.triu(
            torch.ones((sequence_length, sequence_length), device=input_ids.device),
            diagonal=1,
        )
        causal_mask = causal_mask.to(dtype=next(self.parameters()).dtype) * -10000.0
        attention_mask = padding_mask[:, None, None, :] + causal_mask[None, None, :, :]
        encoded = self.item_encoder(
            self.add_position_embedding(input_ids),
            self.build_query_states(input_ids),
            attention_mask,
            output_all_encoded_layers=True,
        )
        return encoded[-1]


class GRU4Rec(nn.Module):
    """RecBole-style GRU4Rec with hidden size aligned to the h128 protocol."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.emb_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.gru_layers = nn.GRU(
            input_size=args.hidden_size,
            hidden_size=args.hidden_size,
            num_layers=1,
            bias=False,
            batch_first=True,
        )
        self.apply(self._init_weights)
        self.item_embeddings.weight.data[0].zero_()

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight)
        elif isinstance(module, nn.GRU):
            xavier_uniform_(module.weight_hh_l0)
            xavier_uniform_(module.weight_ih_l0)

    def finetune(self, input_ids):
        embeddings = self.emb_dropout(self.item_embeddings(input_ids))
        lengths = input_ids.gt(0).sum(1)
        right_padded = embeddings.new_zeros(embeddings.shape)
        for row, length in enumerate(lengths.tolist()):
            if length:
                right_padded[row, :length] = embeddings[row, embeddings.size(1) - length :]
        packed = nn.utils.rnn.pack_padded_sequence(
            right_padded,
            lengths.clamp_min(1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru_layers(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input_ids.size(1),
        )
        restored = embeddings.new_zeros(embeddings.shape)
        for row, length in enumerate(lengths.tolist()):
            if length:
                restored[row, embeddings.size(1) - length :] = output[row, :length]
        return restored


class GNN(nn.Module):
    def __init__(self, embedding_size, step=1):
        super().__init__()
        self.step = step
        self.embedding_size = embedding_size
        self.input_size = embedding_size * 2
        self.gate_size = embedding_size * 3
        self.w_ih = nn.Parameter(torch.empty(self.gate_size, self.input_size))
        self.w_hh = nn.Parameter(torch.empty(self.gate_size, embedding_size))
        self.b_ih = nn.Parameter(torch.empty(self.gate_size))
        self.b_hh = nn.Parameter(torch.empty(self.gate_size))
        self.b_iah = nn.Parameter(torch.empty(embedding_size))
        self.b_ioh = nn.Parameter(torch.empty(embedding_size))
        self.linear_edge_in = nn.Linear(embedding_size, embedding_size, bias=True)
        self.linear_edge_out = nn.Linear(embedding_size, embedding_size, bias=True)

    def gnn_cell(self, adjacency, hidden):
        input_in = torch.matmul(adjacency[:, :, : adjacency.size(1)], self.linear_edge_in(hidden)) + self.b_iah
        input_out = torch.matmul(adjacency[:, :, adjacency.size(1) :], self.linear_edge_out(hidden)) + self.b_ioh
        inputs = torch.cat([input_in, input_out], 2)
        gi = nn.functional.linear(inputs, self.w_ih, self.b_ih)
        gh = nn.functional.linear(hidden, self.w_hh, self.b_hh)
        i_r, i_i, i_n = gi.chunk(3, 2)
        h_r, h_i, h_n = gh.chunk(3, 2)
        reset_gate = torch.sigmoid(i_r + h_r)
        input_gate = torch.sigmoid(i_i + h_i)
        new_gate = torch.tanh(i_n + reset_gate * h_n)
        return (1 - input_gate) * hidden + input_gate * new_gate

    def forward(self, adjacency, hidden):
        for _ in range(self.step):
            hidden = self.gnn_cell(adjacency, hidden)
        return hidden


class SRGNN(nn.Module):
    """Official SR-GNN session encoder, returning per-position states for CCE."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embedding_size = args.hidden_size
        self.step = getattr(args, "step", 1)
        self.item_embeddings = nn.Embedding(args.item_size, self.embedding_size, padding_idx=0)
        self.gnn = GNN(self.embedding_size, self.step)
        self.linear_one = nn.Linear(self.embedding_size, self.embedding_size, bias=True)
        self.linear_two = nn.Linear(self.embedding_size, self.embedding_size, bias=True)
        self.linear_three = nn.Linear(self.embedding_size, 1, bias=False)
        self.linear_transform = nn.Linear(self.embedding_size * 2, self.embedding_size, bias=True)
        self._reset_parameters()
        self.item_embeddings.weight.data[0].zero_()

    def _reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.embedding_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def _get_slice(self, item_seq):
        device = item_seq.device
        mask = item_seq.gt(0)
        items, adjacency, alias_inputs = [], [], []
        max_n_node = item_seq.size(1)
        sequences = item_seq.detach().cpu().numpy()
        for user_input in sequences:
            node = np.unique(user_input)
            items.append(node.tolist() + (max_n_node - len(node)) * [0])
            graph = np.zeros((max_n_node, max_n_node), dtype=np.float32)
            for index in range(len(user_input) - 1):
                if user_input[index] == 0 or user_input[index + 1] == 0:
                    continue
                source = np.where(node == user_input[index])[0][0]
                target = np.where(node == user_input[index + 1])[0][0]
                graph[source][target] = 1
            incoming = np.sum(graph, 0)
            incoming[np.where(incoming == 0)] = 1
            outgoing = np.sum(graph, 1)
            outgoing[np.where(outgoing == 0)] = 1
            graph_in = np.divide(graph, incoming)
            graph_out = np.divide(graph.transpose(), outgoing)
            adjacency.append(np.concatenate([graph_in, graph_out]).transpose())
            alias_inputs.append([np.where(node == item)[0][0] for item in user_input])
        return (
            torch.tensor(alias_inputs, dtype=torch.long, device=device),
            torch.tensor(np.array(adjacency), dtype=torch.float32, device=device),
            torch.tensor(items, dtype=torch.long, device=device),
            mask,
        )

    def finetune(self, item_seq):
        alias_inputs, adjacency, items, mask = self._get_slice(item_seq)
        hidden = self.gnn(adjacency, self.item_embeddings(items))
        alias_inputs = alias_inputs.unsqueeze(-1).expand(-1, -1, self.embedding_size)
        seq_hidden = torch.gather(hidden, dim=1, index=alias_inputs)
        lengths = mask.sum(1).clamp_min(1) - 1
        last_hidden = seq_hidden[torch.arange(item_seq.size(0), device=item_seq.device), lengths]
        query = self.linear_one(last_hidden).unsqueeze(1)
        alpha = self.linear_three(torch.sigmoid(query + self.linear_two(seq_hidden)))
        local_state = alpha * seq_hidden * mask.unsqueeze(-1).to(seq_hidden.dtype)
        last_repeated = last_hidden.unsqueeze(1).expand_as(seq_hidden)
        return self.linear_transform(torch.cat([local_state, last_repeated], dim=-1))


def model_for(args):
    if args.model == "sasrec":
        return SASRec(args)
    if args.model == "sas_miq":
        return SASRecWindowedMIQ(args)
    if args.model == "gru4rec":
        return GRU4Rec(args)
    if args.model == "srgnn":
        return SRGNN(args)
    raise ValueError(f"Unsupported model: {args.model}")
