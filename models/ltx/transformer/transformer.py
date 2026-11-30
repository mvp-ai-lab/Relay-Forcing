# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from torch.nn import functional as F

from .attention import Attention
from .feed_forward import FeedForward


def rms_norm(x, eps):
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


class VideoTransformerBlock(nn.Module):
    def __init__(self, width, heads, head_dim, context_dim, norm_eps):
        super().__init__()
        self.norm_eps = norm_eps
        args = dict(query_dim=width, heads=heads, dim_head=head_dim, norm_eps=norm_eps, apply_gated_attention=True)
        self.attn1 = Attention(**args)
        self.attn2 = Attention(context_dim=context_dim, **args)
        self.ff = FeedForward(width, width)
        self.scale_shift_table = nn.Parameter(torch.zeros(9, width))
        self.prompt_scale_shift_table = nn.Parameter(torch.zeros(2, context_dim))
        self.camera_adaln_head = None

    def forward(self, x, timestep, prompt, context, pe, lengths, text_lengths, text_mask, camera_adaln):
        values = self.scale_shift_table.to(timestep) + timestep.unflatten(-1, (9, -1))
        sa, ca, ga, sf, cf, gf, st, ct, gt = values.unbind(2)
        if camera_adaln is not None:
            delta = camera_adaln if self.camera_adaln_head is None else self.camera_adaln_head(camera_adaln)
            delta = delta.to(timestep).unflatten(-1, (4, x.size(-1)))
            da, ea, df, ef = delta.unbind(2)
            sa, ca, sf, cf = sa + da, ca + ea, sf + df, cf + ef
        normalized = rms_norm(x, self.norm_eps) * (1 + ca) + sa
        x = x + self.attn1(normalized, pe=pe, query_lengths=lengths, key_lengths=lengths) * ga
        normalized = rms_norm(x, self.norm_eps) * (1 + ct) + st
        shift, scale = (self.prompt_scale_shift_table.to(x) + prompt.unflatten(-1, (2, -1))).unbind(2)
        x = (
            x
            + self.attn2(
                normalized,
                context=context * (1 + scale) + shift,
                mask=text_mask,
                query_lengths=lengths,
                key_lengths=text_lengths,
            )
            * gt
        )
        return x + self.ff(rms_norm(x, self.norm_eps) * (1 + cf) + sf) * gf
