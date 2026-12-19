"""Input and output conventions of the 4-band CUHK-CR1 EMRDM checkpoint."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_pair(rgb_path, nir_path):
    """Read an aligned uint8 RGB + NIR pair; return normalized float32 1×4×256×256."""
    with Image.open(rgb_path) as image:
        if image.mode != "RGB":
            raise ValueError(f"{rgb_path}: an 8-bit RGB image is needed, but the mode is {image.mode}.")
        rgb = np.asarray(image).copy()
    with Image.open(nir_path) as image:
        if image.mode not in {"L", "RGB"}:
            raise ValueError(f"{nir_path}: an 8-bit grayscale or RGB near-infrared image is needed.")
        nir = np.asarray(image).copy()
    # The official loader takes channel 0 for NIR images stored as RGB.
    if nir.ndim == 3:
        nir = nir[..., 0]
    if rgb.shape[:2] != nir.shape:
        raise ValueError("The RGB and NIR images must show the same scene with the same size and pixel positions.")
    bands = np.concatenate([rgb, nir[..., None]], axis=-1).astype(np.float32)
    if nir.shape == (512, 512):
        bands = _half_size(bands)
    elif nir.shape != (256, 256):
        raise ValueError(f"Input size {nir.shape}. Use an aligned 512×512 original or a 256×256 patch.")
    normalized = (bands / 255) * 2 - 1
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


def _half_size(bands):
    """Separable, antialiased bicubic at scale 1/2, using CUHK's symmetric boundary."""
    # Cubic weights at the eight sample positions used by the official imresize.
    weights = torch.tensor([-3, -9, 29, 111, 111, 29, -9, -3], dtype=torch.float32) / 256
    chw = torch.from_numpy(bands.transpose(2, 0, 1))
    padded = torch.cat((chw[:, :3].flip([1]), chw, chw[:, -3:].flip([1])), dim=1).contiguous()
    channels, height, width = chw.shape
    vertical = torch.empty(channels, height // 2, width)
    for row in range(height // 2):
        start = 2 * row
        for band in range(channels):
            vertical[band, row] = padded[band, start:start + 8].T.mv(weights)
    padded = torch.cat((vertical[:, :, :3].flip([2]), vertical, vertical[:, :, -3:].flip([2])), dim=2)
    output = torch.empty(channels, height // 2, width // 2)
    for col in range(width // 2):
        start = 2 * col
        for band in range(channels):
            output[band, :, col] = padded[band, :, start:start + 8].mv(weights)
    return output.permute(1, 2, 0).numpy()


def as_bands(tensor):
    """Convert BCHW normalized model output to a CPU float32 HWC array in [0,1]."""
    if tensor.shape != (1, 4, 256, 256):
        raise ValueError(f"The expected output size is (1,4,256,256), but it is {tuple(tensor.shape)}.")
    if not torch.isfinite(tensor).all().item():
        raise ValueError("The restored image contains NaN or infinity.")
    return ((tensor[0].detach().cpu().float().permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy()


def as_uint8(bands):
    return (255 * bands).astype(np.uint8)


def save_restoration(output_dir, bands):
    """Save RGB/NIR views plus all four bands for subsequent analysis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pixels = as_uint8(bands)
    Image.fromarray(pixels[:, :, :3]).save(output_dir / "restored_rgb.png")
    Image.fromarray(pixels[:, :, 3]).save(output_dir / "restored_nir.png")
    np.save(output_dir / "restored_rgbnir.npy", bands)
