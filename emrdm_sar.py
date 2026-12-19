"""Mac/CPU inference for the official SEN12MS-CR EMRDM checkpoint (Sentinel-1 SAR + Sentinel-2 L1C).

The network is the same HDiT as CUHK-CR1 with 28 input channels
(noisy state 13 + S1 VV,VH 2 + cloudy S2 13) and 13 output bands.
Adapted from Ly403/EMRDM commit 257d2a15e3572551ce40ab9d62cdded0346455e6 (AGPL-3.0):
  - sampler: ResidualEulerEDMSampler (gamma = s_churn / num_steps, no cap),
  - conditioning: CloudRemovalWrapper, cat(noisy * c_in, S1, S2) along channels,
  - preprocessing: sgm/data/sentinel/sentinel.py process_MS / process_SAR ('default'),
    then SEN12MSCRInterface maps [0, 1] to [-1, 1].
emrdm_network.py and emrdm_inference.py are reused unchanged.
"""

from pathlib import Path

import numpy as np
import torch
import yaml

from emrdm_inference import residual_denoise
from emrdm_network import ImageTransformer, TokenMerge, TokenSplit

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / 'assets' / 'sen12mscr' / 'sen12mscr.ckpt'
CONFIG = ROOT / 'assets' / 'sen12mscr' / 'sentinel-test-project.yaml'
S2_BANDS = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'B12')
S1_BANDS = ('VV', 'VH')
RGB = (3, 2, 1)   # B4, B3, B2 as in the authors' S1andS2_to_rgb


def process_s2(dn):
    """L1C digital numbers (reflectance x 10000, harmonised) -> [-1, 1], as the official loader."""
    img = np.clip(np.asarray(dn, dtype=np.float32), 0, 10000) / 10000
    return np.nan_to_num(img) * 2 - 1


def process_s1(db):
    """Backscatter in dB (VV, VH) -> [-1, 1], as the official loader."""
    img = (np.clip(np.asarray(db, dtype=np.float32), -25, 0) + 25) / 25
    return np.nan_to_num(img) * 2 - 1


def load_sar_model(checkpoint_path=CHECKPOINT, device='mps', config_path=CONFIG):
    """Build the 28-in/13-out network and load the authors' EMA weights strictly."""
    config = yaml.safe_load(Path(config_path).read_text())['model']['params']
    params = dict(config['network_config']['params'])
    width, patch = params['widths'][0], params['patch_size']
    # emrdm_network.ImageTransformer only admits the CR1 shape; build that, then
    # swap the two channel-dependent layers. Strict loading checks every shape.
    network = ImageTransformer(**{**params, 'in_channels': 8, 'out_channels': 4})
    network.patch_in = TokenMerge(params['in_channels'], width, patch)
    network.patch_out = TokenSplit(width, params['out_channels'], patch, False)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    prefix = 'model.diffusion_model.'
    weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if config['use_ema']:
        for key, _ in network.named_parameters():
            weights[key] = state['model_ema.diffusion_model' + key.replace('.', '')]
    network.load_state_dict(weights, strict=True)
    network.test_config = config
    return network.eval().to(device)


@torch.inference_mode()
def sample(model, mu, cond, seed=3407, num_steps=None):
    """Residual Euler EDM sampling with separate residual mean (mu) and concatenated condition.

    With cond = mu this is the same computation as emrdm_inference.restore.
    Noise comes from a seeded CPU generator in the same order as restore:
    the initial state first, then one draw per churned step.
    """
    device = next(model.parameters()).device
    mu = mu.to(device=device, dtype=torch.float32)
    cond = cond.to(device=device, dtype=torch.float32)
    if not (torch.isfinite(mu).all() and torch.isfinite(cond).all()):
        raise ValueError("The input contains NaN or infinity.")
    config = model.test_config
    alpha = config['sigma_st_config']['params']['alpha']
    scaling = config['denoiser_config']['params']['scaling_config']['params']
    sampler = config['sampler_config']['params']
    discretizer = sampler['discretization_config']['params']
    num_steps = sampler['num_steps'] if num_steps is None else num_steps
    rho = discretizer.get('rho', 7.)
    lo = discretizer['sigma_min'] ** (1 / rho)
    hi = discretizer['sigma_max'] ** (1 / rho)
    ramp = torch.linspace(0, 1, num_steps, device=device)
    sigmas = torch.cat(((hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1)))

    rng = torch.Generator(device='cpu').manual_seed(seed)
    def noise():
        return torch.randn(mu.shape, generator=rng, dtype=torch.float32).to(device)
    def sigma_to_st(sigma):
        return 1 / (1 + alpha * sigma)

    st = sigma_to_st(sigmas[0])
    x = ((1 - st) / st) * mu + sigmas[0] * noise()
    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        use_churn = sampler['s_tmin'] <= sigma.item() <= sampler['s_tmax']
        gamma = sampler['s_churn'] / num_steps if use_churn else 0.
        sigma_hat = sigma * (1 + gamma)
        st, st_hat = sigma_to_st(sigma), sigma_to_st(sigma_hat)
        if gamma > 0:
            eps = noise() * sampler['s_noise']
            x = x + ((1-st_hat)/st_hat - (1-st)/st) * mu + eps * (sigma_hat**2 - sigma**2).sqrt()
        denoised = residual_denoise(model, x, cond, sigma_hat, st_hat, scaling)
        st_derivative = -alpha / (1 + alpha * sigma_hat) ** 2
        direction = (-st_derivative / st_hat**2) * mu - (denoised + (1-st_hat)/st_hat * mu - x) / sigma_hat
        x = x + (next_sigma - sigma_hat) * direction
    return x


def restore_sar(model, s2, s1, seed=3407, num_steps=None):
    """s2: [B, 13, H, W] and s1: [B, 2, H, W], both already in [-1, 1]. Returns unclipped [B, 13, H, W]."""
    if s2.ndim != 4 or s2.shape[1] != 13 or s1.ndim != 4 or s1.shape[1] != 2 or s1.shape[2:] != s2.shape[2:]:
        raise ValueError("Expected S2 [B, 13, H, W] and S1 [B, 2, H, W] on the same grid.")
    if min(s2.shape[-2:]) < 16 or any(size % 8 for size in s2.shape[-2:]):
        raise ValueError("Height and width must both be at least 16 and divisible by 8.")
    return sample(model, s2, torch.cat((s1, s2), dim=1), seed=seed, num_steps=num_steps)
