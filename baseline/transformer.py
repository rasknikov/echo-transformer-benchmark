import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_causal_mask(block_size):
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
    return mask.view(1, 1, block_size, block_size)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, block_size=128):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.block_size = block_size

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.register_buffer("causal_mask", build_causal_mask(block_size))

    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        if dim != self.dim:
            raise ValueError("input dim must match model dim")
        if seq_len > self.block_size:
            raise ValueError("sequence length cannot exceed block_size")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, block_size=128):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads=num_heads, block_size=block_size)
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TransformerStack(nn.Module):
    def __init__(self, dim, depth=4, num_heads=4, block_size=128):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim,
                    num_heads=num_heads,
                    block_size=block_size,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def build_position_indices(seq_len, block_size, device):
    if seq_len > block_size:
        raise ValueError("sequence length cannot exceed block_size")

    return torch.arange(seq_len, device=device)


class TransformerBaselineLM(nn.Module):
    def __init__(self, vocab_size, dim=128, depth=4, num_heads=4, block_size=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.block_size = block_size

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(block_size, dim)
        self.blocks = TransformerStack(
            dim,
            depth=depth,
            num_heads=num_heads,
            block_size=block_size,
        )
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        _, seq_len = idx.shape
        positions = build_position_indices(seq_len, self.block_size, idx.device)
        token_embeddings = self.token_emb(idx)
        position_embeddings = self.pos_emb(positions)

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

