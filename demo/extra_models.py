"""Two more official EMRDM models for the prepared Sentinel-2 places. Exploratory.

  radar  SEN12MS-CR weights: one cloudy photo (13 bands, before atmospheric correction) + a Sentinel-1 radar image.
         Uses emrdm_sar.py; the same sampler as CUHK-CR1 with the radar added to the condition.
  three  Sen2_MTC_New weights: three photos of the same place on different dates (R, G, B, NIR, surface
         reflectance) -> one color image. Uses emrdm_mtc.py.

They need bands and dates that an ordinary photo does not have, so they run only on demo/extra_inputs/.
"""
import json
from pathlib import Path

import numpy as np
import torch

from emrdm_mtc import load_mtc_model, process, temporal_denoise
from emrdm_sar import load_sar_model, process_s1, process_s2

INPUTS = Path(__file__).resolve().parent / 'extra_inputs'
LOADERS = {'radar': load_sar_model, 'three': load_mtc_model}
RGB_NIR = [3, 2, 1, 7]   # B4, B3, B2, B8 of the 13 Sentinel-2 bands


def kinds(place):
    """Which of these models have prepared inputs for this place."""
    f = INPUTS / place / 'source.json'
    meta = json.loads(f.read_text()) if f.exists() else {}
    found = [k for k, key in (('radar', 'radar_model'), ('three', 'three_photo_model')) if key in meta]
    return found + ['mix'] * ('three' in found and (INPUTS / place / 'scl_dates.npz').exists())   # 'mix': see combine.py


def stretch_to(ref_dn):
    """Display only: one linear stretch per band from the clear photo's 1st / 99.5th percentiles (reflectance 0..1)."""
    ref = np.clip(ref_dn / 1e4, 0, 1)
    lo, hi = np.percentile(ref, 1, axis=(1, 2)), np.percentile(ref, 99.5, axis=(1, 2))

    def show(x01):   # C x H x W -> H x W x C uint8
        n = len(x01)
        y = (np.moveaxis(x01, 0, -1) - lo[:n]) / (hi[:n] - lo[:n] + 1e-9)
        return np.rint(np.clip(y, 0, 1) * 255).astype(np.uint8)
    return show


def gray(x01):   # the radar picture: -18 dB black, +8 dB white (about the 1st and 99th percentiles of the four places)
    return np.repeat(np.rint(np.clip(np.nan_to_num(x01), 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)


def load_input(kind, place):
    """Model tensors, the picture shown as input, the clear photo, more input pictures, and tensor -> picture."""
    z = np.load(INPUTS / place / 'inputs.npz')
    meta = json.loads((INPUTS / place / 'source.json').read_text())
    if kind == 'radar':
        m = meta['radar_model']; show = stretch_to(z['clear_l1c'])
        s2 = torch.from_numpy(process_s2(z['s2_l1c']))[None]; s1 = torch.from_numpy(process_s1(z['s1_db']))[None]
        d = m['radar_days_from_cloudy']
        when = f"{abs(d):.1f} days {'before' if d < 0 else 'after'} the photo"
        return {'tensors': (s2, torch.cat((s1, s2), 1)), 'input': show(np.clip(z['s2_l1c'][RGB_NIR] / 1e4, 0, 1)),
                'ref': show(np.clip(z['clear_l1c'] / 1e4, 0, 1)), 'ref_label': f"Clear reference ({m['clear_date']})",
                'figs': [(gray((z['s1_db'][0] + 18) / 26), f'Photo + radar: radar image (VV), {when}')],
                'view': lambda t: show(((t[0].clamp(-1, 1) + 1) / 2).cpu().numpy()[RGB_NIR])}
    m = meta['three_photo_model']; show = stretch_to(z['clear_l2a'])
    photos = [show(np.clip(p / 1e4, 0, 1)) for p in z['three_l2a']]
    day = lambda n: 'the cloudy photo' if n == 0 else f"{abs(n)} days {'before' if n < 0 else 'after'}"
    return {'tensors': (torch.from_numpy(process(z['three_l2a']))[None],), 'input': photos[0],
            'ref': show(np.clip(z['clear_l2a'] / 1e4, 0, 1)), 'ref_label': f"Clear reference ({m['clear_date']})",
            'figs': [(p[..., :3], f'3 photos: {date}, {day(n)}') for p, date, n in zip(photos, m['dates'], m['days_from_date0'])],
            'view': lambda t: show(((t[0].clamp(-1, 1) + 1) / 2).cpu().numpy())}


@torch.inference_mode()
def restore_three_steps(model, cloudy, seed=3407, num_steps=None):
    """emrdm_mtc.restore_mtc, one Euler update at a time (same operations, same random draws in the same order).
    The sampler keeps one state per date; the shown state and the final image are their mean, as in restore_mtc."""
    device = next(model.parameters()).device
    cloudy = cloudy.to(device=device, dtype=torch.float32)
    config = model.test_config
    alpha = config['sigma_st_config']['params']['alpha']
    scaling = config['denoiser_config']['params']['scaling_config']['params']
    sampler = config['sampler_config']['params']
    disc = sampler['discretization_config']['params']
    num_steps = num_steps or sampler['num_steps']
    rho = disc.get('rho', 7.)
    ramp = torch.linspace(0, 1, num_steps)   # on the CPU, see restore_mtc
    hi, lo = disc['sigma_max'] ** (1 / rho), disc['sigma_min'] ** (1 / rho)
    sigmas = torch.cat(((hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1))).to(device)
    mu = cloudy[:, :, :3]
    rng = torch.Generator(device='cpu').manual_seed(seed)

    def noise():
        return torch.randn(mu.shape, generator=rng, dtype=torch.float32).to(device)

    def to_st(s):
        return 1 / (1 + alpha * s)

    st = to_st(sigmas[0])
    x = ((1 - st) / st) * mu + sigmas[0] * noise()
    yield {'step': 0, 'sigma': sigmas[0].item(), 'state': (st * x).mean(1).cpu(), 'estimate': None, 'final': None}
    for i, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        gamma = sampler['s_churn'] / num_steps if sampler['s_tmin'] <= sigma.item() <= sampler['s_tmax'] else 0.
        sigma_hat = sigma * (1 + gamma)
        st, st_hat = to_st(sigma), to_st(sigma_hat)
        if gamma > 0:
            eps = noise() * sampler['s_noise']
            x = x + ((1 - st_hat) / st_hat - (1 - st) / st) * mu + eps * (sigma_hat ** 2 - sigma ** 2).sqrt()
        denoised = temporal_denoise(model, x, cloudy, sigma_hat, st_hat, scaling)
        st_derivative = -alpha / (1 + alpha * sigma_hat) ** 2
        direction = (-st_derivative / st_hat ** 2) * mu - (denoised[:, None] + (1 - st_hat) / st_hat * mu - x) / sigma_hat
        x = x + (next_sigma - sigma_hat) * direction
        yield {'step': i + 1, 'sigma': next_sigma.item(), 'state': (to_st(next_sigma) * x).mean(1).cpu(),
               'estimate': denoised.cpu(), 'final': x.mean(1).cpu() if i == num_steps - 1 else None}
