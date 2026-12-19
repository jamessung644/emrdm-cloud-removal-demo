# EMRDM Cloud Removal Demo

Remove thin clouds from a satellite image on your own computer, and watch every sampling step in the browser.

The model is a reproduction of [EMRDM](https://github.com/Ly403/EMRDM) (Liu et al., CVPR 2025, [arXiv:2503.23717](https://arxiv.org/abs/2503.23717)), trained from scratch on the CUHK-CR1 thin cloud dataset. This is a student project and not the authors' official code.

## Quick start

You need Python 3.11 or newer and about 1 GB of free disk space. A GPU is not required.

**macOS or Linux**

```bash
git clone https://github.com/jamessung644/emrdm-cloud-removal-demo.git
cd emrdm-cloud-removal-demo
bash run_demo.command
```

**Windows**: download the repository and double-click `run_demo.bat`.

The first run installs the packages and downloads the model weights (157 MB). Then the page opens at http://127.0.0.1:7861. Press Ctrl+C in the terminal to stop.

1. Pick one of the four satellite images, or upload your own.
2. Press **Remove clouds**. One run takes about 8 seconds on an Apple M5. "Mean of 4" takes four times as long.
3. Drag the handle in **Result · before/after** to compare.

Your images stay on your computer. The server only listens on 127.0.0.1.

## What to expect

![Cloudy input, result and clear photo for Chuncheon and Taipei](docs/examples.png)

The four included images are free Sentinel-2 photos (10 m per pixel). They are much harder than the test set, because the model was trained on sharper images (about 0.5 m per pixel).

- **Thin haze** is partly removed, and the colors can shift.
- **Thick clouds stay.** One photo has no information about the ground under them.
- **Photos without a near-infrared (NIR) band** give unreliable results. The page shows a warning.
- The result is an estimate. Do not use it as a measurement.

## Scores on the CUHK-CR1 test set

PSNR in dB / SSIM / LPIPS. Four sampling steps, average of three noise seeds.

| Model | All 134 images | 114 images without duplicates |
|---|---|---|
| Paper | 27.281 / 0.8007 / 0.0218 | not reported |
| Authors' weights, our evaluation | 27.264 / 0.8000 / 0.0219 | 26.081 / 0.7786 / 0.0243 |
| **This model** (seed 3407) | 27.307 / 0.7984 / 0.0218 | 26.110 / 0.7767 / 0.0242 |

16 of the 134 test images are exact copies of training images, and 4 more are repeats inside the test set. The second column leaves them out, so it is the fairer number. The PSNR difference between the two models is too small to call one of them better.

Training: 534 image pairs, 500 epochs (22,500 updates), batch size 12, learning rate 1e-4, one NVIDIA RTX 2000 Ada.

## Compare with the authors' weights (optional)

```bash
.venv/bin/python get_weights.py --official
```

This downloads 626 MB from the authors' Google Drive. Restart the demo, and both models run side by side from the same noise.

## Files

| File | Content |
|---|---|
| `demo/app.py`, `demo/engine.py`, `demo/static/` | Local web page and server (Python standard library only) |
| `emrdm_network.py`, `emrdm_inference.py` | Network and sampler |
| `image_io.py` | Image loading for the CUHK-CR1 format |
| `get_weights.py` | Downloads the weights and checks their SHA-256 |

## Tested on

macOS on an Apple M5 with Python 3.11, using the GPU (MPS) and the CPU. Windows, Linux and NVIDIA GPUs should work but have not been tested. Set `EMRDM_DEVICE=cpu` if the GPU causes problems.

## License and credits

- **Code:** AGPL-3.0, the same license as EMRDM. `emrdm_network.py` and `emrdm_inference.py` are adapted from [Ly403/EMRDM](https://github.com/Ly403/EMRDM), commit `257d2a1`. Changes: the code was reduced to single-image inference, and the NATTEN attention was rewritten in plain PyTorch so that it runs without CUDA.
- **Training data:** CUHK-CR1 by [Sui et al., 2024](https://github.com/littlebeen/DDPM-Enhancement-for-Cloud-Removal). The dataset is not included here, and its page does not state a license. Please check with its authors before you use the weights for anything other than study or research.
- **Example images:** contain modified Copernicus Sentinel data 2026. Dates and product IDs are in each `source.json`.
- AI tools (Claude Code and OpenAI Codex) were used to write much of the code.

```bibtex
@inproceedings{liu2025emrdm,
  title     = {Effective Cloud Removal for Remote Sensing Images by an Improved Mean-Reverting Denoising Model with Elucidated Design Space},
  author    = {Liu, Yi and Li, Wengen and Guan, Jihong and Zhou, Shuigeng and Zhang, Yichao},
  booktitle = {CVPR},
  year      = {2025}
}
```
