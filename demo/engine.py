"""EMRDM cloud-removal inference for the local demo (Apple MPS, NVIDIA CUDA or CPU).

Uses the project's Mac port (emrdm_inference.py, emrdm_network.py, image_io.py) unchanged.
Sampling follows the server evaluation: 4-step residual Euler sampler; 'mean4' averages 4 samples whose
seeds are seed + j*10_000_000 (j = 0..3), exactly like server ensemble.py, so member 0 equals 'default'.
"""
import io, os, sys, threading, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from emrdm_inference import load_model, residual_denoise, restore   # noqa: E402
from image_io import read_pair                                      # noqa: E402
from extra_models import LOADERS                                    # noqa: E402

SEED_STEP = 10_000_000
METHODS = {'default': 1, 'mean4': 4}
# Per-band (R, G, B, NIR) 2nd/98th percentiles of CUHK-CR1 training images, median over images (8-bit).
# Inputs are stretched to the cloudy-image targets; clear references (display only) to the clear-image targets.
CLOUD_P2, CLOUD_P98 = np.array([120, 122, 121, 106.]), np.array([188, 184, 182, 196.])
CLEAR_P2, CLEAR_P98 = np.array([110, 86, 84, 83.]), np.array([211, 214, 216, 209.])
SIZE = 256

MODEL_FILES = {
    'ours_s3407': ('Ours (reproduction, seed 3407, 500 epochs)', ROOT / 'demo' / 'models' / 'ours_s3407_ema_only.ckpt',
                   'Trained from scratch on CUHK-CR1 (500 epochs, EMA weights). Chosen as our main model before the test evaluation.'),
    'official': ('Official EMRDM (released weights)', ROOT / 'assets' / 'cuhk-cr1.ckpt',
                 'CUHK-CR1 weights released by the EMRDM authors (for comparison).'),
    'radar': ('Photo + radar (official SEN12MS-CR weights)', ROOT / 'assets' / 'sen12mscr' / 'sen12mscr.ckpt',
              'One cloudy photo (13 bands) and a Sentinel-1 radar image. Only for the four prepared places. Exploratory.'),
    'three': ('3 photos (official Sen2_MTC_New weights)', ROOT / 'assets' / 'sen2mtcnew' / 'sen2mtcnew.ckpt',
              'Three photos of the same place on different dates. Only for Taipei, Yunlin and Zhongli. Exploratory.'),
}
KIND = {'radar': 'radar', 'three': 'three'}            # every other file reads one RGB + NIR photo ('photo')
GET = {'official': '--official', 'radar': '--radar', 'three': '--three'}   # get_weights.py options of the optional files
PAPER_STEPS = {'photo': 4, 'color': 4, 'radar': 5, 'three': 5, 'mix': 5}   # num_steps of the official test configurations
SEC_PER_STEP = {'photo': 1.9, 'color': 1.9, 'radar': 1.9, 'three': 0.6, 'mix': 5.2}   # measured on an Apple M5 (MPS), for the time estimate only

# What the page offers: id -> label, kind, the weight files it uses (one after the other), note
_COLOR = 'One photo, color only. The near-infrared band is replaced by the brightness of the photo. Not the setting of the paper. '
_NIR = 'One photo, color and near-infrared: the setting of the paper. '
_MIX = ("The one-photo model cleans the cloudy parts of three photos. Then the authors' 3-photo model joins them. Only for Taipei, "
        'Yunlin and Zhongli. My combination, no new training. ')
CHOICES = {}
for _id, _who, _file, _note in (('official', 'Official EMRDM', 'official', "The EMRDM authors' CUHK-CR1 weights."),
                                ('ours', 'Our EMRDM', 'ours_s3407', 'Our reproduction, trained from scratch on CUHK-CR1 (500 epochs).')):
    CHOICES[_id + '_rgb'] = (_who + ' (color only)', 'color', (_file,), _COLOR + _note)
    CHOICES[_id + '_three'] = (_who + ' + 3 photos', 'mix', (_file, 'three'), _MIX + _note)
    CHOICES[_id + '_nir'] = (_who + ' + NIR', 'photo', (_file,), _NIR + _note)
CHOICES['three'] = ('3 photos alone (official Sen2_MTC_New weights)', 'three', ('three',), MODEL_FILES['three'][2])
CHOICES['radar'] = (MODEL_FILES['radar'][0], 'radar', ('radar',), MODEL_FILES['radar'][2])
GROUPS = [   # the page shows one group at a time
    {'id': 'rgb', 'title': '1. EMRDM', 'sub': 'One photo, color only', 'ids': ['official_rgb', 'ours_rgb']},
    {'id': 'three', 'title': '2. EMRDM + 3 photos', 'sub': 'Three dates, color + NIR', 'ids': ['official_three', 'ours_three']},
    {'id': 'nir', 'title': '3. EMRDM + NIR', 'sub': 'One photo, color + near-infrared', 'ids': ['official_nir', 'ours_nir']},
    {'id': 'more', 'title': 'Other models', 'sub': '3 photos alone, photo + radar', 'ids': ['three', 'radar']}]


def kind_of(key):
    return KIND.get(key, 'photo')


@torch.inference_mode()
def restore_steps(model, cloudy, seed=3407, num_steps=None, cond=None):
    """emrdm_inference.restore, one Euler update at a time (same operations, same random draws in the same order).

    Yields step 0 (the starting state) and then one record per update:
      state    - sampler state in image units (s * x), as in restore(..., return_trace=True)
      estimate - the denoiser's clear-image estimate used for that update (None at step 0)
      final    - the restored image (only on the last update; identical to restore())
    cond is what the network reads next to the noisy state. It is the cloudy image itself, except for the radar
    model, which also gets the radar image (then this equals emrdm_sar.sample).
    """
    device = next(model.parameters()).device
    cloudy = cloudy.to(device=device, dtype=torch.float32)
    cond = cloudy if cond is None else cond.to(device=device, dtype=torch.float32)
    config = model.test_config
    alpha = config['sigma_st_config']['params']['alpha']
    scaling = config['denoiser_config']['params']['scaling_config']['params']
    sampler = config['sampler_config']['params']
    discretizer = sampler['discretization_config']['params']
    if num_steps is None:
        num_steps = sampler['num_steps']
    rho = discretizer.get('rho', 7.)
    lo = discretizer['sigma_min'] ** (1 / rho)
    hi = discretizer['sigma_max'] ** (1 / rho)
    ramp = torch.linspace(0, 1, num_steps, device=device)
    sigmas = torch.cat(((hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1)))
    rng = torch.Generator(device='cpu').manual_seed(seed)

    def noise():
        return torch.randn(cloudy.shape, generator=rng, dtype=torch.float32).to(device)

    def sigma_to_st(sigma):
        return 1 / (1 + alpha * sigma)

    st = sigma_to_st(sigmas[0])
    x = ((1 - st) / st) * cloudy + sigmas[0] * noise()
    yield {'step': 0, 'sigma': sigmas[0].item(), 'state': (st * x).detach().cpu(), 'estimate': None, 'final': None}
    for i, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        use_churn = sampler['s_tmin'] <= sigma.item() <= sampler['s_tmax']
        gamma = sampler['s_churn'] / num_steps if use_churn else 0.
        sigma_hat = sigma * (1 + gamma)
        st, st_hat = sigma_to_st(sigma), sigma_to_st(sigma_hat)
        if gamma > 0:
            eps = noise() * sampler['s_noise']
            x = x + ((1-st_hat)/st_hat - (1-st)/st) * cloudy + eps * (sigma_hat**2 - sigma**2).sqrt()
        denoised = residual_denoise(model, x, cond, sigma_hat, st_hat, scaling)
        st_derivative = -alpha / (1 + alpha * sigma_hat) ** 2
        direction = (-st_derivative / st_hat**2) * cloudy - (denoised + (1-st_hat)/st_hat * cloudy - x) / sigma_hat
        x = x + (next_sigma - sigma_hat) * direction
        yield {'step': i + 1, 'sigma': next_sigma.item(), 'state': (sigma_to_st(next_sigma) * x).detach().cpu(),
               'estimate': denoised.detach().cpu(), 'final': x.detach().cpu() if i == num_steps - 1 else None}


def stretch(bands, p2_target, p98_target):
    """Per-band linear map: the image's own 2nd/98th percentiles -> targets (8-bit units), clipped to 0..255."""
    lo, hi = np.percentile(bands, 2, axis=(0, 1)), np.percentile(bands, 98, axis=(0, 1))
    scale = (p98_target - p2_target) / np.maximum(hi - lo, 1e-6)
    return np.clip((bands - lo) * scale + p2_target, 0, 255)


def to_tensor(bands255):
    x = bands255.astype(np.float32) / 255 * 2 - 1
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)


def to_uint8(t):
    """[-1,1] BCHW tensor -> HxWx4 uint8 (same rounding as an 8-bit PNG save)."""
    x = ((t[0].detach().cpu().float().permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy()
    return np.rint(x * 255).astype(np.uint8)


def png(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format='PNG'); return buf.getvalue()


def psnr4(a8, b8):
    mse = np.mean((a8.astype(np.float64) - b8.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def square_256(img):
    """Center-crop to a square and resize to 256x256 (bicubic, antialiased)."""
    w, h = img.size; s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img if s == SIZE else img.resize((SIZE, SIZE), Image.BICUBIC, reducing_gap=None)


class Engine:
    def __init__(self):
        self.device = os.environ.get('EMRDM_DEVICE') or (
            'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {}
        self.lock = threading.Lock()
        for p in sorted((ROOT / 'demo' / 'models').glob('*.ckpt')):   # extra checkpoints dropped in later (e.g. candidate C)
            key = p.stem
            if not any(v[1] == p for v in MODEL_FILES.values()):
                MODEL_FILES[key] = (p.stem, p, 'Extra checkpoint (demo/models)')
                CHOICES[key] = (p.stem, 'photo', (key,), 'Extra checkpoint (demo/models)'); GROUPS[-1]['ids'].append(key)

    def model_list(self):
        out = []
        for k, (label, kind, uses, note) in CHOICES.items():
            missing = [f for f in uses if not MODEL_FILES[f][1].exists()]
            out.append({'id': k, 'label': label, 'note': note, 'available': not missing, 'kind': kind, 'steps': PAPER_STEPS[kind],
                        'sec': SEC_PER_STEP[kind], 'get': ' '.join(GET[f] for f in missing if f in GET)})
        return out

    def model(self, key):
        if key not in self.models:
            loader = LOADERS.get(kind_of(key), load_model)
            self.models[key] = loader(str(MODEL_FILES[key][1]), device=self.device)
        return self.models[key]

    # ---- inputs: each returns (cloudy tensor, reference uint8 HxWx4 or None, notes)
    def from_sentinel2(self, folder, normalize=True, nir=True):
        x = np.load(folder / 'cloudy.npy'); y = np.load(folder / 'clear.npy')
        if not nir: x[..., 3] = x[..., :3].mean(-1)   # 'color only': brightness instead of near-infrared
        if not normalize:   # fixed scale: reflectance 0..0.3 -> 0..255
            fx = np.clip(x / 0.3 * 255, 0, 255); fy = np.clip(y / 0.3 * 255, 0, 255)
        else:
            fx = stretch(x, CLOUD_P2, CLOUD_P98); fy = stretch(y, CLEAR_P2, CLEAR_P98)
        return to_tensor(fx), np.rint(fy).astype(np.uint8)

    def from_cuhk(self, folder):
        c = read_pair(folder / 'cloud_rgb.png', folder / 'cloud_nir.png')
        r = read_pair(folder / 'reference_rgb.png', folder / 'reference_nir.png')
        return c, to_uint8(r)

    def from_upload(self, rgb_bytes, nir_bytes=None, normalize=True):
        rgb = square_256(Image.open(io.BytesIO(rgb_bytes)).convert('RGB'))
        a = np.asarray(rgb).astype(np.float32)
        if nir_bytes:
            nir = square_256(Image.open(io.BytesIO(nir_bytes)).convert('L'))
            n = np.asarray(nir).astype(np.float32); approx = False
        else:
            n = a.mean(-1); approx = True   # no NIR band: brightness as a stand-in (the model was never trained on this)
        bands = np.concatenate([a, n[..., None]], -1)
        if normalize:
            bands = stretch(bands, CLOUD_P2, CLOUD_P98)
        return to_tensor(bands), approx

    # ---- inference
    def run(self, cloudy, model_key, method='mean4', seed=3407, steps=4):
        samples = METHODS[method]
        with self.lock:
            t0 = time.time(); m = self.model(model_key); load_s = time.time() - t0
            total, times = None, []
            for j in range(samples):
                t = time.time()
                r = restore(m, cloudy, seed=seed + j * SEED_STEP, num_steps=steps)
                if self.device == 'mps': torch.mps.synchronize()
                times.append(time.time() - t)
                total = r.cpu() if total is None else total + r.cpu()
        out = total / samples
        return {'output': to_uint8(out), 'input': to_uint8(cloudy), 'seconds': times, 'load_seconds': load_s}
