"""Single-date HDiT for EMRDM, adapted from Ly403/EMRDM (AGPL-3.0).

Source: sgm/modules/diffusionmodules/k_diffusion/image_transformer.py,
axial_rope.py and layers.py at 257d2a15e3572551ce40ab9d62cdded0346455e6.
The architecture and tensor names follow the authors' k-diffusion based model.
On Mac, neighborhood attention uses the same shifted-in boundary windows as
NATTEN 0.17.1, with PyTorch operations and bounded temporary buffers.
"""

import math
from functools import lru_cache

from einops import rearrange
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def rms_norm(x, scale):
    return x * (scale * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return rms_norm(x, self.scale)


class AdaRMSNorm(nn.Module):
    def __init__(self, width, cond_features):
        super().__init__()
        self.linear = nn.Linear(cond_features, width, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x, cond):
        return rms_norm(x, self.linear(cond)[:, None, None, :] + 1)


class FourierFeatures(nn.Module):
    def __init__(self, out_features):
        super().__init__()
        self.register_buffer('weight', torch.randn(out_features // 2, 1))

    def forward(self, x):
        angles = 2 * math.pi * x @ self.weight.T
        return torch.cat([angles.cos(), angles.sin()], dim=-1)


class AxialRoPE(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        frequencies = torch.linspace(math.log(math.pi), math.log(10 * math.pi), heads * dim // 4 + 1)[:-1].exp()
        self.register_buffer('freqs', frequencies.view(dim // 4, heads).T.contiguous())

    def forward(self, pos):
        return torch.cat([pos[..., None, i:i+1] * self.freqs for i in range(2)], dim=-1)


def rotary(x, theta):
    d = theta.shape[-1]
    x1, x2, rest = x[..., :d], x[..., d:2*d], x[..., 2*d:]
    c, s = theta.cos(), theta.sin()
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, rest), dim=-1)


def axial_positions(height, width, device):
    # Cell centers with the longer spatial axis spanning [-1,1].
    def centers(size):
        radius = size / max(height, width)
        edges = torch.linspace(-radius, radius, size + 1, device=device)
        return (edges[:-1] + edges[1:]) / 2
    return torch.stack(torch.meshgrid(centers(height), centers(width), indexing='ij'), dim=-1)


@lru_cache(maxsize=12)
def neighborhood_indices(height, width, kernel, device):
    if kernel > min(height, width) or kernel % 2 != 1:
        raise ValueError("The odd neighborhood window must fit both image dimensions.")
    rows = (torch.arange(height, device=device) - kernel // 2).clamp(0, height - kernel)
    cols = (torch.arange(width, device=device) - kernel // 2).clamp(0, width - kernel)
    origins = (rows[:, None] * width + cols).reshape(-1, 1)
    offset = torch.arange(kernel, device=device)
    return origins + (offset[:, None] * width + offset).reshape(1, -1)


def _attend_tile(queries, keys, values, neighbors):
    selected_keys = keys[:, :, neighbors, :]
    scores = torch.matmul(queries.unsqueeze(-2), selected_keys.transpose(-2, -1))
    selected_values = values[:, :, neighbors, :]
    return torch.matmul(scores.softmax(dim=-1), selected_values).squeeze(-2)


def neighborhood_attention(q, k, v, height, width, kernel, checkpoint_tiles=False):
    """Use NATTEN's boundary windows, optionally recomputing each tile in backward."""
    indices = neighborhood_indices(height, width, kernel, q.device)
    queries_per_tile = max(1, 6_000_000 // (q.shape[0] * q.shape[1] * kernel**2 * q.shape[-1]))
    blocks = []
    for start in range(0, height * width, queries_per_tile):
        neighbors = indices[start:start + queries_per_tile]
        queries = q[:, :, start:start + len(neighbors), :]
        if checkpoint_tiles:
            block = checkpoint(_attend_tile, queries, k, v, neighbors,
                               use_reentrant=False, preserve_rng_state=False)
        else:
            block = _attend_tile(queries, k, v, neighbors)
        blocks.append(block)
    return torch.cat(blocks, dim=2)

class SelfAttention(nn.Module):
    def __init__(self, width, cond_features, attention, dropout):
        super().__init__()
        self.d_head = attention['d_head']
        heads = width // self.d_head
        self.kernel = attention.get('kernel_size') if attention['type'] == 'neighborhood' else None
        if attention['type'] not in ('neighborhood', 'global'):
            raise ValueError(f"Unsupported attention type: {attention['type']}")
        self.norm = AdaRMSNorm(width, cond_features)
        self.qkv_proj = nn.Linear(width, width * 3, bias=False)
        self.scale = nn.Parameter(torch.full((heads,), 10.0))
        self.pos_emb = AxialRoPE(self.d_head // 2, heads)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.checkpoint_tiles = False

    def forward(self, x, pos, cond):
        height, width = x.shape[1:3]
        projected = self.qkv_proj(self.norm(x, cond))
        q, k, v = rearrange(projected, 'b h w (t n d) -> t b n (h w) d', t=3, d=self.d_head)
        norm_scale = self.scale.sqrt()[:, None, None]
        theta = self.pos_emb(pos.reshape(-1, 2)).movedim(-2, -3)
        def prepare(tensor):
            factor = norm_scale * torch.rsqrt(tensor.square().sum(-1, keepdim=True) + 1e-6)
            return rotary(tensor * factor, theta)
        q, k = prepare(q), prepare(k)
        if self.kernel:
            output = neighborhood_attention(q, k, v, height, width, self.kernel,
                                            self.training and self.checkpoint_tiles and torch.is_grad_enabled())
        else:
            # Each query still attends to the complete key/value sequence.
            output = torch.cat([
                F.scaled_dot_product_attention(chunk.contiguous(), k, v, scale=1.)
                for chunk in q.split(512, dim=2)
            ], dim=2)
        output = rearrange(output, 'b n (h w) d -> b h w (n d)', h=height)
        return x + self.out_proj(self.dropout(output))


class FeedForward(nn.Module):
    def __init__(self, width, ff_width, cond_features=None, dropout=0.):
        super().__init__()
        self.norm = RMSNorm(width) if cond_features is None else AdaRMSNorm(width, cond_features)
        self.up_proj = nn.Linear(width, 2 * ff_width, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.down_proj = nn.Linear(ff_width, width, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x, *cond):
        signal, gate = self.up_proj(self.norm(x, *cond)).chunk(2, dim=-1)
        return x + self.down_proj(self.dropout(signal * F.gelu(gate)))


class MappingNetwork(nn.Module):
    def __init__(self, depth, width, ff_width, dropout):
        super().__init__()
        self.in_norm = RMSNorm(width)
        self.blocks = nn.ModuleList([FeedForward(width, ff_width, dropout=dropout) for _ in range(depth)])
        self.out_norm = RMSNorm(width)

    def forward(self, x):
        x = self.in_norm(x)
        for block in self.blocks:
            x = block(x)
        return self.out_norm(x)


class TransformerLayer(nn.Module):
    def __init__(self, width, ff_width, cond_features, attention, dropout):
        super().__init__()
        self.self_attn = SelfAttention(width, cond_features, attention, dropout)
        self.ff = FeedForward(width, ff_width, cond_features, dropout)

    def forward(self, x, pos, cond):
        return self.ff(self.self_attn(x, pos, cond), cond)


class Level(nn.ModuleList):
    gradient_checkpointing = False

    def forward(self, x, pos, cond):
        for layer in self:
            # torch.utils.checkpoint does not save the MPS RNG in PyTorch 2.12.
            # Retain the small stochastic bottleneck layers so backward uses the
            # original dropout masks. The large CUHK layers have zero dropout.
            has_dropout = layer.self_attn.dropout.p > 0 or layer.ff.dropout.p > 0
            can_recompute = x.device.type != "mps" or not has_dropout
            if self.training and torch.is_grad_enabled() and self.gradient_checkpointing and can_recompute:
                x = checkpoint(layer, x, pos, cond, use_reentrant=False, preserve_rng_state=has_dropout)
            else:
                x = layer(x, pos, cond)
        return x


class TokenMerge(nn.Module):
    def __init__(self, in_features, out_features, patch):
        super().__init__()
        self.patch = tuple(patch)
        self.proj = nn.Linear(in_features * math.prod(patch), out_features, bias=False)

    def forward(self, x):
        return self.proj(rearrange(x, 'b (h ph) (w pw) c -> b h w (ph pw c)', ph=self.patch[0], pw=self.patch[1]))


class TokenSplit(nn.Module):
    def __init__(self, in_features, out_features, patch, with_skip):
        super().__init__()
        self.patch = tuple(patch)
        self.proj = nn.Linear(in_features, out_features * math.prod(patch), bias=False)
        if with_skip:
            self.fac = nn.Parameter(torch.full((1,), 0.5))

    def forward(self, x, skip=None):
        x = rearrange(self.proj(x), 'b h w (ph pw c) -> b (h ph) (w pw) c', ph=self.patch[0], pw=self.patch[1])
        return torch.lerp(skip, x, self.fac) if skip is not None else x


class ImageTransformer(nn.Module):
    def __init__(self, *, widths, depths, d_ffs, self_attns, patch_size, in_channels, out_channels,
                 mapping_width, mapping_d_ff, mapping_depth, dropout_rate=None, mapping_dropout_rate=0.,
                 tanh=False, control_mode=None):
        super().__init__()
        if control_mode is not None or in_channels != 8 or out_channels != 4:
            raise ValueError("This inference model requires the four-band CUHK-CR1 architecture.")
        self.patch_in = TokenMerge(in_channels, widths[0], patch_size)
        self.time_emb = FourierFeatures(mapping_width)
        self.time_in_proj = nn.Linear(mapping_width, mapping_width, bias=False)
        self.mapping = MappingNetwork(mapping_depth, mapping_width, mapping_d_ff, mapping_dropout_rate)
        dropout_rate = dropout_rate or [0.] * len(widths)
        def level(index):
            return Level([
                TransformerLayer(widths[index], d_ffs[index], mapping_width, self_attns[index], dropout_rate[index])
                for _ in range(depths[index])
            ])
        self.down_levels, self.up_levels = nn.ModuleList(), nn.ModuleList()
        for i in range(len(widths) - 1):
            self.down_levels.append(level(i))
            self.up_levels.append(level(i))
        self.mid_level = level(len(widths)-1)
        self.merges = nn.ModuleList([TokenMerge(a, b, (2,2)) for a, b in zip(widths, widths[1:])])
        self.splits = nn.ModuleList([TokenSplit(b, a, (2,2), True) for a, b in zip(widths, widths[1:])])
        self.out_norm = RMSNorm(widths[0])
        self.patch_out = TokenSplit(widths[0], out_channels, patch_size, False)
        nn.init.zeros_(self.patch_out.proj.weight)
        self.tanh = nn.Tanh() if tanh else nn.Identity()

    def forward(self, x, timesteps):
        x = self.patch_in(x.movedim(1, -1))
        pos = axial_positions(*x.shape[1:3], x.device)
        cond = self.mapping(self.time_in_proj(self.time_emb(timesteps[:, None])))
        skips = []
        for level, merge in zip(self.down_levels, self.merges):
            x = level(x, pos, cond)
            skips.append((x, pos))
            x = merge(x)
            pos = rearrange(pos, '(h ph) (w pw) d -> h w (ph pw) d', ph=2, pw=2).mean(-2)
        x = self.mid_level(x, pos, cond)
        for level, split, (skip, pos) in zip(reversed(self.up_levels), reversed(self.splits), reversed(skips)):
            x = level(split(x, skip), pos, cond)
        return self.tanh(self.patch_out(self.out_norm(x))).movedim(-1, 1)
