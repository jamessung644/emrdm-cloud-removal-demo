"""Multi-date EMRDM (official Sen2_MTC_New weights): three cloudy images in, one cloud-free RGB image out.

Adapted from Ly403/EMRDM (AGPL-3.0) at commit 257d2a15e3572551ce40ab9d62cdded0346455e6:
  sgm/modules/diffusionmodules/k_diffusion/image_transformer.py
      ImageTemporalTransformerDenoiserModel, TemporalLevel, TokenMerge.smart_forward, LTAELayer, Temporal_Aggregator
  sgm/modules/diffusionmodules/denoiser.py            TemporalResidualDenoiser
  sgm/modules/diffusionmodules/denoiser_scaling.py    TemporalResidualEDMScaling
  sgm/modules/diffusionmodules/sampling.py            TemporalResidualEDMSampler / TemporalResidualEulerEDMSampler
  sgm/modules/diffusionmodules/wrappers.py            TemporalCloudRemovalWrapper (concatenate along the channel dim 2)
  sgm/data/sen2_mtc_new/sen2_mtc_new.py               input scaling
The transformer layers, token merge/split, mapping network and time embedding are the ones in emrdm_network.py
(unchanged; they load the CUHK-CR1 weights strictly). Only the parts the official test configuration uses are
ported: no positional encoding of dates, 'att_group' aggregation, no padded dates (the official padding test looks at
the network input, which includes the noisy state, so it never fires while sampling).

Data convention (Sen2_MTC_New, per the CTGAN README and the official loader): per date the bands R, G, B, NIR as
reflectance x 10000 in [0, 10000]; the loader divides by 10000 and maps 0..1 to -1..1. The output is R, G, B.
"""

from pathlib import Path

import numpy as np
import torch
import yaml
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from emrdm_network import (AdaRMSNorm, FeedForward, FourierFeatures, Level, MappingNetwork, RMSNorm, TokenMerge,
                           TokenSplit, TransformerLayer, axial_positions)

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'assets' / 'sen2mtcnew' / 'sen2mtcnew.ckpt'
CONFIG = ROOT / 'assets' / 'sen2mtcnew' / 'sen2mtcnew-test-project.yaml'


def process(dn):
    """(..., 4, H, W) R, G, B, NIR digital numbers (reflectance x 10000) -> model range [-1, 1].
    Clipped to the dataset's stated range [0, 10000]; the official loader itself does not clip."""
    x = np.clip(np.asarray(dn, np.float32), 0, 10000) / 10000
    return (x - 0.5) / 0.5


class TemporalLevel(nn.ModuleList):
    """Each layer applied to every date on its own (official TemporalLevel without padded dates).
    The official code pairs dates with cond.repeat(t, 1); repeat_interleave is the same for batch size 1 or one sigma."""

    def forward(self, x, pos, cond):                       # x: (B, T, H, W, C)
        b, t = x.shape[:2]
        y, c = x.flatten(0, 1), cond.repeat_interleave(t, 0)
        for layer in self:
            y = layer(y, pos, c)
        return y.view(b, t, *y.shape[1:])


class TemporalAttention(nn.Module):
    """L-TAE multi-head attention with one learned query per head (official LTAELayer.MultiHeadAttention)."""

    def __init__(self, n_head, d_k, width, cond_features):
        super().__init__()
        self.n_head, self.d_k = n_head, d_k
        self.norm = AdaRMSNorm(width, cond_features)
        self.fc1_k = nn.Linear(width, d_k * n_head)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.Q = nn.Parameter(torch.zeros(n_head, d_k))

    def forward(self, v, cond):                            # v: (B, H, W, T, D)
        b, h, w, t, d = v.shape
        v = self.norm(v.reshape(b, h * w, t, d), cond).reshape(b * h * w, t, d)
        k = self.fc1_k(v).view(b * h * w, t, self.n_head, self.d_k).permute(2, 0, 1, 3)    # (n, BHW, T, d_k)
        attn = (self.Q[:, None, None, :] @ k.transpose(-1, -2) / self.d_k ** 0.5).softmax(-1)   # (n, BHW, 1, T)
        values = v.view(b * h * w, t, self.n_head, d // self.n_head).permute(2, 0, 1, 3)   # head i: channels i*d/n..
        out = (attn @ values).squeeze(-2).permute(1, 0, 2).reshape(b * h * w, d)
        return self.out_proj(out), attn.squeeze(-2)        # (BHW, D), (n, BHW, T)


class TemporalEncoder(nn.Module):
    """Official LTAELayer: attention over dates (no residual), then a conditioned feed-forward block."""

    def __init__(self, width, cond_features, n_head, d_k, mlp):
        super().__init__()
        if mlp[0] != width:
            raise ValueError('temporal mlp[0] must equal the bottleneck width')
        self.n_head = n_head
        self.attention_heads = TemporalAttention(n_head, d_k, width, cond_features)
        self.ff = FeedForward(width, mlp[1], cond_features)

    def forward(self, x, cond):                            # x: (B, T, H, W, C)
        b, t, h, w, d = x.shape
        out, attn = self.attention_heads(x.permute(0, 2, 3, 1, 4), cond)
        out = self.ff(out.view(b, h, w, d), cond)          # (B, H, W, C)
        return out, attn.view(self.n_head, b, h, w, t).permute(0, 1, 4, 2, 3)   # attn: (n, B, T, h, w)


def aggregate(skip, attn):
    """Official Temporal_Aggregator, mode 'att_group', no padded dates: head i's attention weights (resized to the
    skip's size) average the dates of skip channel group i."""
    n, b, t, h, w = attn.shape
    size = skip.shape[2:4]
    a = attn.reshape(n * b, t, h, w)
    a = F.interpolate(a, size=size, mode='bilinear', align_corners=False) if size[0] > w else F.avg_pool2d(a, w // size[0])
    a = a.view(n, b, t, *size)
    groups = torch.stack(skip.movedim(-1, 2).chunk(n, dim=2))       # (n, B, T, C/n, H, W)
    out = (a[:, :, :, None] * groups).sum(2)                         # (n, B, C/n, H, W)
    return torch.cat(list(out), dim=1).movedim(1, -1)                # (B, H, W, C)


class TemporalImageTransformer(nn.Module):
    """Official ImageTemporalTransformerDenoiserInterface with the Sen2_MTC_New test configuration."""

    def __init__(self, *, in_channels, out_channels, patch_size, widths, depths, d_ffs, self_attns, dropout_rate,
                 mapping_depth, mapping_width, mapping_d_ff, mapping_dropout_rate, temporal_n_heads, temporal_d_model,
                 temporal_d_k, temporal_positional_encoding, temporal_agg_mode, temporal_dropout,
                 temporal_use_drouput, temporal_mlp, pad_value=0, tanh=False):
        super().__init__()
        if (in_channels, out_channels) != (7, 3) or temporal_positional_encoding or temporal_agg_mode != 'att_group' \
                or temporal_d_model != widths[-1] or temporal_dropout or tanh:
            raise ValueError('only the official Sen2_MTC_New test configuration is supported')
        self.patch_in = TokenMerge(in_channels, widths[0], patch_size)
        self.time_emb = FourierFeatures(mapping_width)
        self.time_in_proj = nn.Linear(mapping_width, mapping_width, bias=False)
        self.mapping = MappingNetwork(mapping_depth, mapping_width, mapping_d_ff, mapping_dropout_rate)
        def layers(i):
            return [TransformerLayer(widths[i], d_ffs[i], mapping_width, self_attns[i], dropout_rate[i])
                    for _ in range(depths[i])]
        self.down_levels = nn.ModuleList([TemporalLevel(layers(i)) for i in range(len(widths) - 1)])
        self.up_levels = nn.ModuleList([Level(layers(i)) for i in range(len(widths) - 1)])
        self.mid_level = TemporalLevel(layers(len(widths) - 1))
        self.temporal_encoder = TemporalEncoder(widths[-1], mapping_width, temporal_n_heads, temporal_d_k, temporal_mlp)
        self.merges = nn.ModuleList([TokenMerge(a, b, (2, 2)) for a, b in zip(widths, widths[1:])])
        self.splits = nn.ModuleList([TokenSplit(b, a, (2, 2), True) for a, b in zip(widths, widths[1:])])
        self.out_norm = RMSNorm(widths[0])
        self.patch_out = TokenSplit(widths[0], out_channels, patch_size, False)

    def forward(self, x, timesteps, return_attn=False):   # x: (B, T, 7, H, W)
        b, t = x.shape[:2]
        x = self.patch_in(x.flatten(0, 1).movedim(1, -1))
        x = x.view(b, t, *x.shape[1:])                     # (B, T, h, w, C)
        pos = axial_positions(*x.shape[2:4], x.device)
        cond = self.mapping(self.time_in_proj(self.time_emb(timesteps[:, None])))
        skips = []
        for level, merge in zip(self.down_levels, self.merges):
            x = level(x, pos, cond)
            skips.append((x, pos))
            x = merge(x.flatten(0, 1))
            x = x.view(b, t, *x.shape[1:])
            pos = rearrange(pos, '(h ph) (w pw) d -> h w (ph pw) d', ph=2, pw=2).mean(-2)   # official downscale_pos
        x = self.mid_level(x, pos, cond)
        x, attn = self.temporal_encoder(x, cond)
        for level, split, (skip, pos) in zip(reversed(self.up_levels), reversed(self.splits), reversed(skips)):
            x = level(split(x, aggregate(skip, attn)), pos, cond)
        out = self.patch_out(self.out_norm(x)).movedim(-1, 1)
        return (out, attn) if return_attn else out


def load_mtc_model(checkpoint_path=CHECKPOINT, device='mps', config_path=CONFIG):
    """Network tensors and EMA parameters only, loaded strictly (the reference evaluates inside ema_scope)."""
    config = yaml.safe_load(Path(config_path).read_text())['model']['params']
    network = TemporalImageTransformer(**config['network_config']['params'])
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    prefix = 'model.diffusion_model.'
    weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if config['use_ema']:
        for key, _ in network.named_parameters():
            weights[key] = state['model_ema.diffusion_model' + key.replace('.', '')]
    network.load_state_dict(weights, strict=True)
    network.test_config = config
    return network.eval().to(device)


def temporal_denoise(network, x, cond, sigma, st, scaling, return_attn=False):
    """TemporalResidualEDMScaling + TemporalResidualDenoiser (L = number of dates); x: (B, T, 3, H, W)."""
    n_dates = x.shape[1]
    sigma_data = scaling['sigma_input']
    mu_square = (((1 - st) / st) * scaling['sigma_mu']) ** 2
    cov = scaling['sigma_cov'] * (1 - st) / st
    total = sigma.square() / n_dates + sigma_data ** 2 + mu_square + 2 * cov
    c_skip = (sigma_data ** 2 + cov) / total
    c_out = (((sigma.square() / n_dates + mu_square) * sigma_data ** 2 - cov.square()) / total).sqrt()
    c_in = 1 / (sigma.square() + sigma_data ** 2 + mu_square + 2 * cov).sqrt()
    time = (.25 * sigma.log()).expand(x.shape[0])
    out = network(torch.cat((x * c_in, cond), dim=2), time, return_attn=return_attn)
    out, attn = out if return_attn else (out, None)
    denoised = out * c_out + (x * c_skip).mean(1)
    return (denoised, attn) if return_attn else denoised


@torch.inference_mode()
def restore_mtc(model, cloudy, seed=3407, num_steps=None, return_attn=False):
    """cloudy: (B, T, 4, H, W) in [-1, 1], R, G, B, NIR per date. Returns the (B, 3, H, W) RGB result, unclipped.
    Noise comes from a seeded CPU generator (the same numbers on CPU and MPS; not the authors' CUDA stream).
    With return_attn=True also return the last step's date attention (n_heads, B, T, h, w)."""
    if cloudy.ndim != 5 or cloudy.shape[2] != 4:
        raise ValueError('expected a [batch, dates, 4, height, width] tensor (R, G, B, NIR)')
    device = next(model.parameters()).device
    cloudy = cloudy.to(device=device, dtype=torch.float32)
    config = model.test_config
    alpha = config['sigma_st_config']['params']['alpha']
    scaling = config['denoiser_config']['params']['scaling_config']['params']
    sampler = config['sampler_config']['params']
    disc = sampler['discretization_config']['params']
    num_steps = num_steps or sampler['num_steps']
    rho = disc.get('rho', 7.)
    # On the CPU so the churn test s_tmin <= sigma <= s_tmax (s_tmax = 100 = sigma_max here) does not depend on the
    # device's float32 pow: the first sigma is 99.99998 <= 100, so churn is used on every step.
    ramp = torch.linspace(0, 1, num_steps)
    hi, lo = disc['sigma_max'] ** (1 / rho), disc['sigma_min'] ** (1 / rho)
    sigmas = torch.cat(((hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1))).to(device)
    mu = cloudy[:, :, :3]
    rng = torch.Generator(device='cpu').manual_seed(seed)
    noise = lambda: torch.randn(mu.shape, generator=rng, dtype=torch.float32).to(device)
    to_st = lambda s: 1 / (1 + alpha * s)
    st = to_st(sigmas[0])
    x = ((1 - st) / st) * mu + sigmas[0] * noise()
    attn = None
    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        gamma = sampler['s_churn'] / num_steps if sampler['s_tmin'] <= sigma.item() <= sampler['s_tmax'] else 0.
        sigma_hat = sigma * (1 + gamma)
        st, st_hat = to_st(sigma), to_st(sigma_hat)
        if gamma > 0:
            eps = noise() * sampler['s_noise']
            x = x + ((1 - st_hat) / st_hat - (1 - st) / st) * mu + eps * (sigma_hat ** 2 - sigma ** 2).sqrt()
        denoised = temporal_denoise(model, x, cloudy, sigma_hat, st_hat, scaling, return_attn)
        denoised, attn = denoised if return_attn else (denoised, None)
        st_derivative = -alpha / (1 + alpha * sigma_hat) ** 2
        direction = (-st_derivative / st_hat ** 2) * mu - (denoised[:, None] + (1 - st_hat) / st_hat * mu - x) / sigma_hat
        x = x + (next_sigma - sigma_hat) * direction
    return (x.mean(1), attn) if return_attn else x.mean(1)
