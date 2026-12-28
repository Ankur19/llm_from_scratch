import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import precompute_rope, apply_rope

class Head(nn.Module):

    tril: torch.Tensor

    def __init__(self, n_embed: int, head_size: int, context_length: int):
        super().__init__()

        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)

        self.register_buffer('tril', torch.tril(torch.ones(context_length, context_length)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, T, C = x.shape
        head_size = self.key.out_features

        k = self.key(x)
        q = self.query(x)

        scale_factor = 1 / math.sqrt(head_size)

        attn_weights = (q @ k.transpose(-2, -1)) * scale_factor

        attn_weights = attn_weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=-1)

        v = self.value(x)

        return attn_weights @ v


class MultiHeadAttention(nn.Module):

    def __init__(self, n_embed: int, n_heads:int, context_length: int, use_sdpa: bool = False, use_rope: bool = False) -> None:

        super().__init__()
        
        assert n_embed % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = n_embed // n_heads
        self.use_sdpa = use_sdpa
        self.use_rope = use_rope

        if use_rope:
            c, s = precompute_rope(context_length, self.head_dim)

            self.register_buffer("cos", c, persistent=False)
            self.register_buffer("sin", s, persistent=False)
        
        if use_sdpa:
            self.qkv = nn.Linear(n_embed, 3 * n_embed, bias=False)
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
        else:
            self.heads = nn.ModuleList([Head(n_embed, n_embed // n_heads, context_length) for _ in range(n_heads)])
        
        self.proj = nn.Linear(n_embed, n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_sdpa:
            B, T, C = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)

            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            
            # fixes exploding weights
            q = self.q_norm(q)
            k = self.k_norm(k)

            q = apply_rope(q, self.cos[:, :, :T, :], self.sin[:, :, :T, :])
            k = apply_rope(k, self.cos[:, :, :T, :], self.sin[:, :, :T, :])

            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.proj(out)

        x = torch.cat([h(x) for h in self.heads], dim=-1)
        x = self.proj(x)
        return x

if __name__=="__main__":
    batch_size = 2
    context_length = 128
    num_heads=4
    embedding_dim = 32

    input_tensor = torch.randn(batch_size, context_length, embedding_dim)

    mha = MultiHeadAttention(embedding_dim, num_heads, context_length)

    out = mha(input_tensor)

    assert out.shape, (batch_size, context_length, embedding_dim)


