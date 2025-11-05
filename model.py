import math
from typing import Optional

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Create sinusoidal embeddings followed by a small MLP."""

    def __init__(self, hidden_size: int, projection_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = hidden_size
        proj_size = projection_size or hidden_size * 4
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, proj_size),
            nn.SiLU(),
            nn.Linear(proj_size, hidden_size),
        )

    def forward(self, timesteps: torch.LongTensor) -> torch.FloatTensor:
        device = timesteps.device
        half_dim = self.hidden_size // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.hidden_size % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return self.proj(emb)


class AdaLayerNorm(nn.Module):
    def __init__(self, hidden_size: int, cond_dim: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=eps)
        self.to_scale = nn.Linear(cond_dim, hidden_size)
        self.to_shift = nn.Linear(cond_dim, hidden_size)

    def forward(self, hidden_states: torch.FloatTensor, cond: torch.FloatTensor) -> torch.FloatTensor:
        normed = self.norm(hidden_states)
        scale = self.to_scale(cond).unsqueeze(1)
        shift = self.to_shift(cond).unsqueeze(1)
        return normed * (1 + scale) + shift


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        cond_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
        self.norm1 = AdaLayerNorm(hidden_size, cond_dim)
        self.norm2 = AdaLayerNorm(hidden_size, cond_dim)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.FloatTensor, cond: torch.FloatTensor) -> torch.FloatTensor:
        residual = x
        x = self.norm1(x, cond)
        x, _ = self.attn(x, x, x, need_weights=False)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm2(x, cond)
        x = self.mlp(x)
        x = residual + self.dropout(x)
        return x


class DiscreteCondDenoiser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        hidden_size: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        cond_dim: int = 2,
        graph_embed_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.hidden_size = hidden_size

        self.token_embed = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_size)
        self.time_embed = SinusoidalTimeEmbedding(hidden_size)

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        if graph_embed_dim is not None:
            self.graph_proj = nn.Linear(graph_embed_dim, hidden_size)
        else:
            self.graph_proj = None

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    cond_dim=hidden_size,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(hidden_size)
        self.output_proj = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.LongTensor,
        timesteps: torch.LongTensor,
        cond_vec: torch.FloatTensor,
        graph_emb: Optional[torch.FloatTensor] = None,
    ) -> torch.FloatTensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, L]")
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [B]")
        if cond_vec.ndim != 2:
            raise ValueError("cond_vec must have shape [B, C]")
        if input_ids.size(0) != timesteps.size(0) or input_ids.size(0) != cond_vec.size(0):
            raise ValueError("Batch dimension mismatch across inputs")
        if input_ids.size(1) > self.max_seq_len:
            raise ValueError("Sequence length exceeds model maximum")

        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        token_emb = self.token_embed(input_ids)
        positions = torch.arange(seq_len, device=device)
        pos_emb = self.pos_embed(positions)[None, :, :]
        hidden_states = token_emb + pos_emb
        hidden_states = self.dropout(hidden_states)

        time_emb = self.time_embed(timesteps)
        cond_emb = self.cond_mlp(cond_vec)

        cond_context = time_emb + cond_emb
        if self.graph_proj is not None and graph_emb is not None:
            if graph_emb.ndim != 2 or graph_emb.size(0) != batch_size:
                raise ValueError("graph_emb must have shape [B, H_graph]")
            cond_context = cond_context + self.graph_proj(graph_emb)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cond_context)

        hidden_states = self.final_norm(hidden_states)
        logits = self.output_proj(hidden_states)
        return logits
