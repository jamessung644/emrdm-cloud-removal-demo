<div align="center">

<a href="https://www.ncu.edu.tw/"><img src="docs/logos/ncu-emblem.png" height="76" alt="National Central University (國立中央大學), Taiwan"></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.kangwon.ac.kr/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/logos/knu-logo-white.png"><img src="docs/logos/knu-logo.png" height="56" alt="Kangwon National University (강원대학교), Korea"></picture></a>

# EMRDM Cloud Removal Demo

**Remove thin clouds from satellite images in your browser, on your own computer.**

[![Paper: CVPR 2025](https://img.shields.io/badge/paper-CVPR%202025-1f6feb)](https://arxiv.org/abs/2503.23717)
[![Weights: 157 MB](https://img.shields.io/badge/weights-157%20MB-2da44e)](https://github.com/jamessung644/emrdm-cloud-removal-demo/releases/tag/v1.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](requirements.txt)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-6e7781)](LICENSE)

[Quick start](#quick-start) · [Results](#results-and-limits) · [Scores](#scores-on-cuhk-cr1) · [한국어](#한국어) · [繁體中文](#繁體中文)

</div>

This is a PyTorch demo of **EMRDM**, a diffusion model for **satellite image cloud removal** ([Liu et al., CVPR 2025](https://arxiv.org/abs/2503.23717)). I trained the model again from scratch on the CUHK-CR1 thin cloud dataset. The trained weights are included, and you do not need a GPU.

<p align="center">
  <img src="docs/emrdm-cloud-removal-demo-screenshot.jpg" width="720" alt="Cloud removal demo in the browser: a cloudy Sentinel-2 image of Taipei on the left and the result of the EMRDM diffusion model on the right">
</p>

## Quick start

You need Python 3.11 or newer and about 1 GB of free disk space.

**macOS or Linux**

```bash
git clone https://github.com/jamessung644/emrdm-cloud-removal-demo.git
cd emrdm-cloud-removal-demo
bash run_demo.command
```

**Windows**: download the repository (**Code → Download ZIP**), unzip it, and double-click `run_demo.bat`.

The first run installs the packages and downloads the model weights (157 MB). Then the page opens at http://127.0.0.1:7861. Press Ctrl+C in the terminal to stop.

1. Pick one of the four Sentinel-2 images, or upload your own.
2. Press **Remove clouds**. A single run takes about 8 seconds on an Apple M5. "Mean of 4" takes four times as long.
3. Drag the handle in **Result · before/after** to compare.

### Use your own satellite image

Upload a color (RGB) image as PNG or JPG. Add the near-infrared (NIR) image of the same scene if you have it. The model was trained with NIR, so results without it are unreliable, and the page shows a warning. Images are cropped to a square and resized to 256×256.

Your images stay on your computer. The server only listens on 127.0.0.1.

## Results and limits

![Satellite cloud removal before and after: cloudy Sentinel-2 input, EMRDM result and clear photo for Chuncheon and Taipei](docs/sentinel-2-cloud-removal-before-after.png)

The four included images are free Sentinel-2 photos (10 m per pixel). They are much harder than the test set, because the model was trained on sharper images (about 0.5 m per pixel).

- **Thin haze** is partly removed, and the colors can shift.
- **Thick clouds stay.** One photo has no information about the ground under them.
- The result is an estimate. Do not use it as a measurement.

## Scores on CUHK-CR1

PSNR in dB / SSIM / LPIPS on the test set. Four sampling steps, average of three noise seeds.

| Model | All 134 images | 114 images without duplicates |
|---|---|---|
| Paper | 27.281 / 0.8007 / 0.0218 | not reported |
| Authors' weights, my evaluation | 27.264 / 0.8000 / 0.0219 | 26.081 / 0.7786 / 0.0243 |
| **This model** (seed 3407) | 27.307 / 0.7984 / 0.0218 | 26.110 / 0.7767 / 0.0242 |

16 of the 134 test images are exact copies of training images, and 4 more are repeats inside the test set. The second column leaves them out, so it is the fairer number. The PSNR difference between the two models is too small to call one of them better.

Training: 534 image pairs, 500 epochs (22,500 updates), batch size 12, learning rate 1e-4, one NVIDIA RTX 2000 Ada.

### Compare with the authors' weights (optional)

```bash
.venv/bin/python get_weights.py --official
```

This downloads 626 MB from the authors' Google Drive. Restart the demo, and both models run side by side from the same noise.

## How it works

The model has 39.13 million parameters and reads four bands: red, green, blue and near-infrared. It starts from the cloudy image with random noise added and moves to a cloud-free image in four steps. The page shows every step while it is computed.

| File | Content |
|---|---|
| `demo/app.py`, `demo/engine.py`, `demo/static/` | Local web page and server (Python standard library only) |
| `emrdm_network.py`, `emrdm_inference.py` | Network and sampler |
| `image_io.py` | Image loading for the CUHK-CR1 format |
| `get_weights.py` | Downloads the weights and checks their SHA-256 |

**Tested on** macOS on an Apple M5 with Python 3.11, using the GPU (MPS) and the CPU. Windows, Linux and NVIDIA GPUs should work but have not been tested. Set `EMRDM_DEVICE=cpu` if the GPU causes problems.

## 한국어

**위성사진 구름 제거 데모**입니다. CVPR 2025 논문 EMRDM을 CUHK-CR1 데이터셋으로 처음부터 다시 학습해 재현했고, 학습한 가중치도 함께 제공합니다. 위의 명령어 세 줄을 실행하면 브라우저에서 바로 쓸 수 있고, GPU가 없어도 됩니다. 옅은 구름은 일부 걷히지만 두꺼운 구름은 남습니다.

## 繁體中文

這是**衛星影像去雲**的示範程式。我用 CUHK-CR1 資料集從頭訓練，重現了 CVPR 2025 論文 EMRDM，並附上訓練好的權重。執行上面三行指令，就能在瀏覽器中使用，不需要 GPU。薄雲可以去除一部分，但厚雲仍會留下。

## About

A student project by [Suhan Sung](https://jamessung644.github.io/mypage/), an exchange student at National Central University (Taiwan) from Kangwon National University (Korea). It is not an official project of either university or of the EMRDM authors.

## License and credits

- **Code:** AGPL-3.0, the same license as EMRDM. `emrdm_network.py` and `emrdm_inference.py` are adapted from [Ly403/EMRDM](https://github.com/Ly403/EMRDM), commit `257d2a1`. Changes: the code was reduced to single-image inference, and the NATTEN attention was rewritten in plain PyTorch so that it runs without CUDA.
- **Training data:** CUHK-CR1 by [Sui et al., 2024](https://github.com/littlebeen/DDPM-Enhancement-for-Cloud-Removal). The dataset is not included here, and its page does not state a license. Please check with its authors before you use the weights for anything other than study or research.
- **Example images:** contain modified Copernicus Sentinel data 2026. Dates and product IDs are in each `source.json`.
- **University logos** (`docs/logos/`) belong to the two universities and are not covered by the AGPL license. They only show the author's affiliation. Remove them if you reuse this repository.
- AI tools (Claude Code and OpenAI Codex) were used to write much of the code.

If you use this model in your work, please cite the original paper:

```bibtex
@inproceedings{liu2025emrdm,
  title     = {Effective Cloud Removal for Remote Sensing Images by an Improved Mean-Reverting Denoising Model with Elucidated Design Space},
  author    = {Liu, Yi and Li, Wengen and Guan, Jihong and Zhou, Shuigeng and Zhang, Yichao},
  booktitle = {CVPR},
  year      = {2025}
}
```
