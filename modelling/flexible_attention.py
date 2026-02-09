import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class FlexibleAttention(nn.Module):
    def __init__(self, d_model, num_query_heads, num_kv_heads, mask_future=False):
        super().__init__()
        assert d_model % num_query_heads == 0, "d_model must be divisible by num_query_heads"
        assert num_query_heads % num_kv_heads == 0, "Query heads must be divisible by KV heads"
        
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_query_heads #d_k
        self.num_groups = num_query_heads // num_kv_heads
        self.mask_future = mask_future
        
        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)

        kv_dim = num_kv_heads * self.head_dim
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)


    def forward(self, query, key, value, mask=None):
        # query, key, value shape: [batch_size, seq_len, d_model]
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)
        
        # Apply linear projections
        Q = self.q_proj(query)  # (batch_size, seq_len, d_model)
        K = self.k_proj(key)  # (batch_size, seq_len, kv_dim) <- Smaller!
        V = self.v_proj(value)  # (batch_size, seq_len, kv_dim) <- Smaller!

        # Reshape queries for multiple heads
        Q = Q.view(batch_size, seq_len_q, self.num_query_heads, self.head_dim).transpose(1, 2)
        # Shape: (batch_size, num_query_heads, seq_len, head_dim)
        
        # Reshape keys and values for fewer heads
        K = K.view(batch_size, seq_len_k, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len_k, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # Shape: (batch_size, num_kv_heads, seq_len, head_dim)
        
        # Repeat K and V to match the number of query heads
        # Each KV head is shared by num_queries_per_kv query heads
        K = K.repeat_interleave(self.num_groups, dim=1)
        V = V.repeat_interleave(self.num_groups, dim=1)
        # Shape: (batch_size, num_query_heads, seq_len, head_dim)
        
        # Now the rest is identical to Multi-Head Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask != 0
            # Convert (B, K) -> (B, 1, 1, K) so it broadcasts over heads and query positions
            if mask.dim() == 2:
                mask = mask[:, None, None, :]  # (B,1,1,K)
            elif mask.dim() == 4:
                pass
            else:
                raise ValueError(f"Unsupported mask shape {tuple(mask.shape)}; expected (B,K) or (B,1,1,K).")
            # Fill where mask is 0 (padding) with -infinity
            scores = scores.masked_fill(~mask, -1e9)
        
        if self.mask_future:
            causal_mask = torch.triu(
                torch.ones((seq_len_q, seq_len_k), device=scores.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask[None, None, :, :], -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len_q, self.d_model)

        # Apply output projection
        output = self.out_proj(attn_output)
        return output 