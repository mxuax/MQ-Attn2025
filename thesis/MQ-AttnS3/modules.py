import numpy as np

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different
        (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
        (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class Embeddings(nn.Module):
    """Construct the embeddings from item, position.
    """
    def __init__(self, args):
        super(Embeddings, self).__init__()

        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0) # 不要乱用padding_idx
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)

        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

        self.args = args

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        items_embeddings = self.item_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = items_embeddings + position_embeddings
        # 修改属性
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        # 做完self-attention 做一个前馈全连接 LayerNorm 输出
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        # Fixme
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states

class MultiQuerySelfAttention(nn.Module):
    def __init__(self, args):
        super(MultiQuerySelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.num_queries = args.num_queries  # Number of independent queries
        self.hidden_size = args.hidden_size
        
        self.query_list = nn.ModuleList([
            nn.Linear(args.hidden_size, self.all_head_size) for _ in range(self.num_queries)
        ])
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        # Projection layers for query-level attention (over num_queries dimension)
        self.q_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.k_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.v_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.query_pos_emb = nn.Embedding(self.num_queries, self.hidden_size)
        self.out_proj = nn.Linear(args.hidden_size, args.hidden_size)

        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def query_level_attention(self, query_contexts):
        """
        Perform query-level attention to aggregate multiple query contexts.

        Args:
            query_contexts: Tensor of shape [batch_size, seq_len, num_queries, hidden_size].

        Returns:
            aggregated_context: Tensor of shape [batch_size, seq_len, hidden_size].
        """
        # Generate positional indices for queries
        query_pos_indices = torch.arange(self.num_queries, device=query_contexts.device).unsqueeze(0).unsqueeze(1)  # [1, 1, Q]
        query_pos_indices = query_pos_indices.expand(query_contexts.shape[0], query_contexts.shape[1], -1)  # [B, T, Q]
        query_pos_embeddings = self.query_pos_emb(query_pos_indices)  # [B, T, Q, H]
        query_contexts += query_pos_embeddings  # Add positional embeddings
        # Transpose for attention: [batch_size, seq_len, num_queries, hidden_size] 
        # Project Q, K, V for query-level attention
        Q = self.q_proj(query_contexts)  # [batch_size, seq_len, num_queries, hidden_size] 
        K = self.k_proj(query_contexts)  # [batch_size, seq_len, num_queries, hidden_size] 
        V = self.v_proj(query_contexts)  # [batch_size, seq_len, num_queries, hidden_size] 
        # print("Q.shape:", Q.shape)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.hidden_size ** 0.5)  # [B, T, Q, Q]
        
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, T, Q, Q]
        attn_weights = self.attn_dropout(attn_weights)  # Apply dropout
        # exit()
        # Compute weighted sum of V
        attn_output = torch.matmul(attn_weights, V)  # [B, T, H, Q]

        # Aggregate the outputs over the query_num dimension
        aggregated_context = attn_output.mean(dim=-2)  # Mean over query_num -> [B, T, H]

        # Project back to hidden dimension
        aggregated_context = self.out_proj(aggregated_context)  # [B, T, H]

        return aggregated_context

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        # mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)
        # print("input_tensor:",input_tensor.shape) # [B,T,H]
        # print("mixed_key_layer",mixed_key_layer.shape)# [B,T,H]
        
        # query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        # print("value_layer",value_layer.shape)# [B,h,T,H/h]
        
        multiquery_contexts = []  # Store context layers for each query

        for query_proj in self.query_list:
            # Project the specific query
            
            mixed_query_layer = query_proj(input_tensor)
            query_layer = self.transpose_for_scores(mixed_query_layer)  # [batch_size, num_heads, seq_len, H/h]
            # print(input_tensor.shape)
            # print(input_tensor[0].shape)
            # exit()
            # print("query_layer",query_layer.shape)# [B,h,T,H/h]
            
            # Take the dot product between "query" and "key" to get the raw attention scores.
            attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
            # print("attention_scores",attention_scores.shape)# [B,h,T,T]
            
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
            # [batch_size heads seq_len seq_len] scores
            # [batch_size 1 1 seq_len]
            attention_scores = attention_scores + attention_mask
            # print("attention_mask",attention_mask.shape)# [B,1,T,T]
            
            # Normalize the attention scores to probabilities.
            attention_probs = nn.Softmax(dim=-1)(attention_scores)
            
            # This is actually dropping out entire tokens to attend to, which might
            # seem a bit unusual, but is taken from the original Transformer paper.
            # Fixme
            attention_probs = self.attn_dropout(attention_probs)
            # print("attention_probs",attention_probs.shape)# [B,h,T,T]
            context_layer = torch.matmul(attention_probs, value_layer)
            # print("context_layer",context_layer.shape)# [B,h,T,H/h]
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            # print("context_layer",context_layer.shape)#[B,T,h,H/h]
            
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            # print("new_context_layer_shape",new_context_layer_shape)##[B,T,H]
            context_layer = context_layer.view(*new_context_layer_shape)
            # print('context_layer:', context_layer.shape)#[B,T,H]
            multiquery_contexts.append(context_layer)
            

        # Stack the multiquery contexts for query-level attention
        multiquery_contexts = torch.stack(multiquery_contexts, dim=-2)  # [batch_size, seq_len, num_queries, hidden_size]
        # print('multiquery_contexts:', multiquery_contexts.shape)#[B,T,Q,H]
        
        # Apply query-level attention to aggregate contexts
        aggregated_context = self.query_level_attention(multiquery_contexts)  # [batch_size, seq_len, hidden_size]    
        # print('aggregated_context:', aggregated_context.shape)
        
        hidden_states = self.dense(aggregated_context)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states #, multiquery_contexts

class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act

        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)


    def forward(self, input_tensor):

        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        if args.num_queries == 1: self.attention = SelfAttention(args)
        else: self.attention = MultiQuerySelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer)
                                    for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        # print("hidden_states.shape: ", hidden_states.shape)
        # print("attention_mask.shape: ", attention_mask.shape)
        
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask) #hidden_states [B,T,H] attention_mask[B,1,H,H]
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers