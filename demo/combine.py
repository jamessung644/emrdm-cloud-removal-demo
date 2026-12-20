"""EMRDM + 3 photos: a one-photo model (ours or the authors') and the authors' 3-photo model, one after the other.

  1. The one-photo model restores each of the three dates, the same way it restores any photo.
  2. Its answer has the brightness of its training photos, so one straight line per band, fitted on the clear pixels of
     that date, brings it back to reflectance. Only pixels that are not clear are replaced.
  3. The 3-photo model joins the three cleaned dates.

My own experiment, with no new training. In our test it scored lower than the 3-photo model alone.
"""
import numpy as np

from emrdm_mtc import process
from engine import CLOUD_P2, CLOUD_P98, restore_steps, stretch, to_tensor
from extra_models import INPUTS


def clear_dates(place):
    """Clear pixels of each date: Sentinel-2 scene classes 4, 5, 6 and 11, at least 2 pixels away from cloud, cloud shadow
    and missing data."""
    scl = np.load(INPUTS / place / 'scl_dates.npz')['scl']
    bad = np.pad(np.isin(scl, (0, 1, 3, 8, 9, 10)), ((0, 0), (2, 2), (2, 2)), mode='edge')
    near = np.lib.stride_tricks.sliding_window_view(bad, (5, 5), axis=(1, 2)).any((-1, -2))
    return np.isin(scl, (4, 5, 6, 11)) & ~near


def clean_photos(model, place, seed, steps):
    """Generator: yields (photo, step) before each step and returns the input of the 3-photo model."""
    x = np.clip(np.load(INPUTS / place / 'inputs.npz')['three_l2a'] / 1e4, 0, 1).astype(np.float32)
    clear, out = clear_dates(place), x.copy()
    for t in range(len(x)):
        cloudy = to_tensor(stretch(np.moveaxis(x[t], 0, -1), CLOUD_P2, CLOUD_P98))
        records = restore_steps(model, cloudy, seed=seed, num_steps=steps)
        next(records)   # the starting noise
        for k in range(1, steps + 1):
            yield t + 1, k
            final = next(records)['final']
        y = ((final.clamp(-1, 1) + 1) / 2)[0].numpy()
        for c in range(len(y)):
            a, b = np.polyfit(y[c][clear[t]].astype(float), x[t, c][clear[t]].astype(float), 1)
            out[t, c] = np.where(clear[t], x[t, c], np.clip(a * y[c] + b, 0, 1))
    return process(np.rint(out * 1e4).astype(np.float32))
