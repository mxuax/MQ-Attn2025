import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class MultiQueryMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_queries, dropout=0.0, bias=True, bias_kv=False):
        """
        Multi-Query Multi-Head Attention Module.

        Args:
            embed_dim (int): Dimensionality of input embeddings (E).
            num_heads (int): Number of attention heads (H).
            num_queries (int): Number of independent queries.
            dropout (float): Dropout probability for attention weights.
            bias (bool): Whether to add bias to the linear projections.
        """
        super(MultiQueryMultiHeadAttention, self).__init__()

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_queries = num_queries
        self.dropout = dropout

        # Separate projection weights for each query
        self.q_proj_list = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim, bias=bias) for _ in range(num_queries)
        ])
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias_kv)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias_kv)

        # Output projection (shared across all queries)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        # Dropout
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, query_list, key, value, attn_mask=None, key_padding_mask=None):
        """
        Forward pass for Multi-Query Multi-Head Attention.

        Args:
            query_list: List of query tensors, each of shape (batch_size, seq_len_q, embed_dim).
            key: Key tensor, shape (batch_size, seq_len_k, embed_dim).
            value: Value tensor, shape (batch_size, seq_len_k, embed_dim).
            attn_mask: Attention mask of shape (seq_len_q, seq_len_k) or (batch_size, seq_len_q, seq_len_k).
            key_padding_mask: Padding mask of shape (batch_size, seq_len_k), where True indicates padding.

        Returns:
            attn_outputs: List of attention outputs, each of shape (batch_size, seq_len_q, embed_dim).
            attn_weights_list: List of attention weights, each of shape (batch_size, num_heads, seq_len_q, seq_len_k).
        """
        batch_size, seq_len_k, _ = key.size()
        seq_len_q = query_list[0].size(1)  # Assuming all queries have the same sequence length

        # Project keys and values (shared across all queries)
        K = self.k_proj(key)  # Shape: (batch_size, seq_len_k, embed_dim)
        V = self.v_proj(value)  # Shape: (batch_size, seq_len_k, embed_dim)

        # Reshape K and V for multi-head attention
        K = K.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)  # (batch_size, num_heads, seq_len_k, head_dim)
        V = V.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)  # (batch_size, num_heads, seq_len_k, head_dim)

        attn_outputs = []
        attn_weights_list = []

        for i, query in enumerate(query_list):
            # Project query for this specific query
            Q = self.q_proj_list[i](query)  # Shape: (batch_size, seq_len_q, embed_dim)

            # Reshape Q for multi-head attention
            Q = Q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)  # (batch_size, num_heads, seq_len_q, head_dim)
            
            # Compute attention scores
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (batch_size, num_heads, seq_len_q, seq_len_q)
            # print("attn_scores[0][0]: ", attn_scores[0][0])
            
            # Apply attention mask, if provided
            if attn_mask is not None:
                # # print("attn_mask.dim(): ", attn_mask.dim())
                if attn_mask.dim() == 2:  # Shape: [seq_len_q, seq_len_q]
                    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len_q, seq_len_q)
                elif attn_mask.dim() == 3:  # Shape: [batch_size, seq_len_q, seq_len_k]
                    attn_mask = attn_mask.unsqueeze(1)  # (batch_size, 1, seq_len_q, seq_len_q)
                attn_mask = attn_mask.expand(batch_size, self.num_heads, seq_len_q, seq_len_q)
                attn_scores = attn_scores.masked_fill(attn_mask, float('-inf'))  # Masked positions get -inf
                
            # Apply key padding mask, if provided
            if key_padding_mask is not None:
                key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, seq_len_k)
                attn_scores = attn_scores.masked_fill(key_padding_mask, float('-inf'))

            # Compute attention weights
            attn_weights = F.softmax(attn_scores, dim=-1)  # (batch_size, num_heads, seq_len_q, seq_len_k)
            attn_weights = self.attn_dropout(attn_weights)  # Apply dropout
            # Concatenate all heads and project the output

            attn_output = torch.matmul(attn_weights, V)  # (batch_size, num_heads, seq_len_q, head_dim)
            # # print("attn_output[0]:", attn_output[0])
            
            # Concatenate all heads and project the output
            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.embed_dim)  # (batch_size, seq_len_q, embed_dim)
            attn_output = self.out_proj(attn_output)  # Final linear projection

            # Append the outputs and weights for this query
            attn_outputs.append(attn_output)
            attn_weights_list.append(attn_weights)

        return attn_outputs, attn_weights_list
        
class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

# pls use the following self-made multihead attention layer
# in case your pytorch version is below 1.16 or for other reasons
# https://github.com/pmixer/TiSASRec.pytorch/blob/master/model.py

class SASRecMultiQuery(torch.nn.Module):
    def __init__(self, user_num, item_num, args):
        super(SASRecMultiQuery, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.query_window = args.query_window
        self.hidden_units = args.hidden_units
        self.dev = args.device

        # TODO: loss += args.l2_emb for regularizing embedding vectors during training
        # https://stackoverflow.com/questions/42704283/adding-l1-l2-regularization-in-pytorch
        # Embedding layers
        self.item_emb = torch.nn.Embedding(self.item_num + 1 + self.query_window,  # +1 for padding, +query_window for dummy items
                                           self.hidden_units,
                                           padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.maxlen+1, args.hidden_units, padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        self.attention_layernorms = torch.nn.ModuleList() # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        # Learnable attention layers for final attention over query_num
        self.q_proj = nn.Linear(self.hidden_units, self.hidden_units)  # Query projection
        self.k_proj = nn.Linear(self.hidden_units, self.hidden_units)  # Key projection
        self.v_proj = nn.Linear(self.hidden_units, self.hidden_units)  # Value projection
        self.out_proj = nn.Linear(self.hidden_units, self.hidden_units)  # Final output projection

        # self.weighted_sum_layer = nn.Linear(self.query_window, 1)

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = MultiQueryMultiHeadAttention(self.hidden_units,
                                                          args.num_heads,
                                                          self.query_window,
                                                          args.dropout_rate)

            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

            # self.pos_sigmoid = torch.nn.Sigmoid()
            # self.neg_sigmoid = torch.nn.Sigmoid()

    def add_dummy_items(self, seqs):
        """
        Add dummy items to the sequence for query inputs based on the query_window.
        Each dummy item is represented by a unique negative ID.
        """
        if not isinstance(seqs, torch.Tensor):
            seqs = torch.tensor(seqs, device=self.dev, dtype=torch.long)
        batch_size, seq_len = seqs.shape
        dummy_items = torch.arange(self.item_num + 1, self.item_num + 1 + self.query_window, device=self.dev)
        dummy_items = dummy_items.repeat(batch_size, 1).unsqueeze(1)  # Shape: [batch_size, 1, query_window]

        # Create query inputs by shifting the sequence and appending dummy items
        query_inputs = [seqs]  # Start with the original sequence
        modified_seqs = seqs.clone()
        for i in range(1, self.query_window):
            # Create a new sequence for this query window
            # Find the valid (non-zero) part of the sequence
            valid_mask = modified_seqs != 0  # Boolean mask for valid items
            
            valid_indices = 200 - valid_mask.sum(dim=1)  # Count of valid items per sequence
            # Replace the first valid item with the dummy item and shift the rest
            modified_seqs = modified_seqs[:, :-1]
            zeros_column = torch.zeros((batch_size, 1), device=modified_seqs.device, dtype=modified_seqs.dtype)
            modified_seqs = torch.cat([zeros_column, modified_seqs], dim=1)
            insert_values = torch.full((batch_size,), self.item_num + i, device=modified_seqs.device, dtype=modified_seqs.dtype)
            modified_seqs.scatter_(1, valid_indices.unsqueeze(1), insert_values.unsqueeze(1)) 
            '''
            for b in range(batch_size):
                valid_count = valid_indices[b]
                # # print(valid_count)
                # # print("modified_seqs.shape: ", modified_seqs.shape)
                if valid_count > 0:
                    # Insert dummy item at the beginning of valid items
                    modified_seqs[b, valid_count - i - 1] = dummy_items[b, i]
            '''
            new_seqs = modified_seqs.clone()
            query_inputs.append(new_seqs)
        
        return query_inputs

    def log2feats(self, log_seqs): # TODO: fp64 and int64 as default in python, trim?
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.item_emb.embedding_dim ** 0.5
        poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])
        # TODO: directly do tensor = torch.arange(1, xxx, device='cuda') to save extra overheads
        poss *= (log_seqs != 0)
        seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))
        seqs = self.emb_dropout(seqs)

        tl = seqs.shape[1] # time dim len for enforce causality
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))
        query_inputs = self.add_dummy_items(log_seqs)
        embedded_query_inputs = []  # To store embedded queries
        for query in query_inputs:
            # Embed query items
            query_emb = self.item_emb(query)
            query_emb *= self.item_emb.embedding_dim ** 0.5  # Scale embeddings

            # Generate positional indices for the query
            query_pos = torch.arange(1, query.shape[1] + 1, device=self.dev).unsqueeze(0).repeat(query.shape[0], 1)
            query_pos *= (query != 0).long()  # Mask padding indices
            query_emb += self.pos_emb(query_pos)  # Add positional embeddings
            embedded_query_inputs.append(query_emb)
        
        for i in range(len(self.attention_layers)):
            # # # print("seqs.shape: ",seqs.shape)
            # seqs = self.attention_layernorms[i](seqs)
            # Q = self.attention_layernorms[i](seqs)
            normalized_query_inputs = []
            for query_emb in embedded_query_inputs:
                normalized_query_inputs.append(self.attention_layernorms[i](query_emb))

            embedded_query_inputs = normalized_query_inputs  # Update normalized query embeddings
            mha_outputs, attentions = self.attention_layers[i](embedded_query_inputs, seqs, seqs, 
                                            attn_mask=attention_mask)
            mha_outputs = torch.stack(mha_outputs, dim=-1)  # Shape: [batch_size, seq_len, embed_dim, query_window]

            

            # Attention over the query_num dimension with learnable parameters
            # Transpose for attention: [batch_size, seq_len, query_num, hidden_dim]
            mha_outputs_transposed = mha_outputs.permute(0, 1, 3, 2)  # [B, T, Q, H]

            # Project Q, K, V
            Q = self.q_proj(mha_outputs_transposed)  # [B, T, Q, H]
            K = self.k_proj(mha_outputs_transposed)  # [B, T, Q, H]
            V = self.v_proj(mha_outputs_transposed)  # [B, T, Q, H]
            
            last_item_feature = V[:, -1, :, :].transpose(-2, -1)  # Shape: [batch_size, embed_dim, query_window]
            mean = last_item_feature.mean(dim=1, keepdim=True)  # Shape: [batch_size, 1, query_window]
            variance = last_item_feature.var(dim=1, keepdim=True, unbiased=False)  # Shape: [batch_size, 1, query_window]

            # Normalize
            epsilon = 1e-8  # Small constant to avoid division by zero
            normalized_feature = (last_item_feature - mean) / torch.sqrt(variance + epsilon)  # Shape: [batch_size, embed_dim, query_window]
            last_item_variance = torch.var(normalized_feature, dim=-1)  # Variance across the query_window dimension

            # Compute attention scores
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.hidden_units ** 0.5)  # [B, T, Q, Q]
            attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, T, Q, Q]
            # Apply attention weights
            attn_output = torch.matmul(attn_weights, V)  # [B, T, Q, H]
            # Aggregate the outputs over the query_num dimension
            attn_output = attn_output.mean(dim=-2)  # Mean over query_num -> [B, T, H]
            # Project back to hidden dimension
            attn_output = self.out_proj(attn_output)  # [B, T, H]
            
            seqs = embedded_query_inputs[0] + attn_output
            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)

        log_feats = self.last_layernorm(seqs)
        return log_feats, last_item_variance
    

    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs): # for training        
        log_feats, var = self.log2feats(log_seqs) # user_ids hasn't been used yet
        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))
        k = log_feats * pos_embs
        # print("log_feats.shape: ", log_feats.shape)
        # print("pos_embs.shape: ", pos_embs.shape)
        # print("log_feats[0]: ", log_feats[0])
        # print("pos_embs[0]: ", pos_embs[0])
        # print("log_feats * pos_embs[0]: ", k[0])
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)
        # pos_pred = self.pos_sigmoid(pos_logits)
        # neg_pred = self.neg_sigmoid(neg_logits)
        return pos_logits, neg_logits, var # pos_pred, neg_pred

    def predict(self, user_ids, log_seqs, item_indices): # for inference
        log_feats, last_item_variance = self.log2feats(log_seqs) # user_ids hasn't been used yet

        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste
        
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev)) # (U, I, C)

        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        final_feat = final_feat.squeeze()
        # preds = self.pos_sigmoid(logits) # rank same item list for different users
        # # # print("final_feat: ", final_feat)
        return logits, last_item_variance # preds # (U, I)
