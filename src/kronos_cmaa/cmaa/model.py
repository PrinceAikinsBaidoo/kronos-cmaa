"""The adapter network: Kronos queries cross-attend over a day's headlines plus a null token.

    token_j = q_j + Attention(q_j, [null] + headlines)       j = last-bar state, context-mean state
    c       = MLP(concat(token_1, token_2))                  last layer zero at initialisation

The residual connection (q_j + ...) is what lets cmaa_zero (null token only) still use Kronos.
Variants (docs/CMAA_DESIGN.md): cmaa, cmaa_zero, cmaa_shuffled (same network, other inputs),
cmaa_nokronos (learned queries), cmaa_meanpool (mean of headline tokens instead of attention).
"""

from __future__ import annotations

import torch
from torch import nn


class CMAA(nn.Module):
    def __init__(self, kron_dim: int, head_feat: int, width: int = 32, heads: int = 4, dropout: float = 0.1,
                 head_hidden: int = 32, variant: str = "cmaa", zero_init_head: bool = True):
        super().__init__()
        self.variant = variant
        if variant == "cmaa_nokronos":
            self.queries = nn.Parameter(torch.randn(2, width) * 0.02)
        else:
            self.q_proj = nn.Linear(kron_dim, width)
            self.q_type = nn.Parameter(torch.zeros(2, width))
        self.h_proj = nn.Linear(head_feat, width)
        self.h_norm = nn.LayerNorm(width)
        self.null = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.pool_out = nn.Linear(width, width)          # meanpool's stand-in for the attention output map
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * width, head_hidden), nn.GELU(), nn.Linear(head_hidden, 1))
        if zero_init_head:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, kq: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """kq [B, 2, kron_dim]; h [B, L, head_feat]; mask [B, L] True where a headline is present."""
        B = h.shape[0]
        if self.variant == "cmaa_nokronos":
            q = self.queries.unsqueeze(0).expand(B, -1, -1)
        else:
            q = self.q_proj(kq) + self.q_type
        if self.variant == "cmaa_zero":
            mask = torch.zeros_like(mask)
        hk = self.h_norm(self.h_proj(h))
        kv = torch.cat([self.null.expand(B, -1, -1), hk], dim=1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=h.device), mask], dim=1)
        if self.variant == "cmaa_meanpool":
            w = valid.unsqueeze(-1).float()
            pooled = (kv * w).sum(1) / w.sum(1)
            a = self.pool_out(pooled).unsqueeze(1).expand(-1, 2, -1)
        else:
            a, _ = self.attn(q, kv, kv, key_padding_mask=~valid, need_weights=False)
        z = q + self.drop(a)
        return self.head(z.reshape(B, -1)).squeeze(-1)
