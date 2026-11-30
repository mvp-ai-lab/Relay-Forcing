# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from torch.nn import functional as F

from models.attention import FlashAttention

from .rope import apply_split_rotary_emb


class Attention(nn.Module):
    def __init__(self, query_dim, heads, dim_head, context_dim=None, norm_eps=1e-6, apply_gated_attention=False):
        super().__init__()
        width = heads * dim_head
        self.heads, self.dim_head = heads, dim_head
        self.q_norm = nn.RMSNorm(width, eps=norm_eps)
        self.k_norm = nn.RMSNorm(width, eps=norm_eps)
        self.to_q = nn.Linear(query_dim, width)
        self.to_k = nn.Linear(context_dim or query_dim, width)
        self.to_v = nn.Linear(context_dim or query_dim, width)
        self.to_gate_logits = nn.Linear(query_dim, heads) if apply_gated_attention else None
        self.to_out = nn.Sequential(nn.Linear(width, query_dim), nn.Identity())
        self.flash = FlashAttention()

    def forward(self, x, *, context=None, pe=None, query_lengths, key_lengths, mask=None):
        context = x if context is None else context
        shape = (self.heads, self.dim_head)
        q = self.q_norm(self.to_q(x)).unflatten(-1, shape)
        k = self.k_norm(self.to_k(context)).unflatten(-1, shape)
        v = self.to_v(context).unflatten(-1, shape)
        if pe is not None:
            q, k = (apply_split_rotary_emb(value.transpose(1, 2), *pe).transpose(1, 2) for value in (q, k))
        active = [i for i, (n, m) in enumerate(zip(query_lengths, key_lengths, strict=True)) if n and m]
        out = q * 0 + (k.sum() + v.sum()) * 0
        if active:
            qs = [q[i, : query_lengths[i]] for i in active]
            ks = [k[i, : key_lengths[i]] for i in active]
            vs = [v[i, : key_lengths[i]] for i in active]
            if mask is None:
                nq = [len(row) for row in qs]
                nk = [len(row) for row in ks]
                packed = self.flash(
                    torch.cat(qs),
                    torch.cat(ks),
                    torch.cat(vs),
                    q_lens=torch.tensor(nq, dtype=torch.int32),
                    k_lens=torch.tensor(nk, dtype=torch.int32),
                )
                rows = packed.split(nq)
            else:
                rows = [
                    F.scaled_dot_product_attention(
                        qi.transpose(0, 1)[None],
                        ki.transpose(0, 1)[None],
                        vi.transpose(0, 1)[None],
                        attn_mask=mask[i, :, :, : len(ki)],
                    )[0].transpose(0, 1)
                    for i, qi, ki, vi in zip(active, qs, ks, vs, strict=True)
                ]
            values = torch.stack([F.pad(row, (0, 0, 0, 0, 0, x.size(1) - len(row))) for row in rows])
            out = out.index_add(0, torch.tensor(active, device=x.device), values)
        if self.to_gate_logits is not None:
            out = out * (2 * self.to_gate_logits(x).sigmoid()).unsqueeze(-1)
        valid = (
            torch.arange(x.size(1), device=x.device)[None] < torch.as_tensor(query_lengths, device=x.device)[:, None]
        )
        present = torch.as_tensor(key_lengths, device=x.device) > 0
        return self.to_out(out.flatten(2)) * (valid & present[:, None]).unsqueeze(-1)
