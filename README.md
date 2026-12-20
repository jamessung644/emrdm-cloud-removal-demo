<div align="center">

<a href="https://www.ncu.edu.tw/"><img src="docs/logos/ncu-emblem.png" height="76" alt="National Central University (國立中央大學), Taiwan"></a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.kangwon.ac.kr/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/logos/knu-logo-white.png"><img src="docs/logos/knu-logo.png" height="56" alt="Kangwon National University (강원대학교), Korea"></picture></a>

# EMRDM Cloud Removal Demo

**Remove thin clouds from satellite images in your browser, on your own computer.**

[![Try it online](https://img.shields.io/badge/try%20it-Hugging%20Face-ff9d00)](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal)
[![Paper: CVPR 2025](https://img.shields.io/badge/paper-CVPR%202025-1f6feb)](https://arxiv.org/abs/2503.23717)
[![Weights: 157 MB](https://img.shields.io/badge/weights-157%20MB-2da44e)](https://github.com/jamessung644/emrdm-cloud-removal-demo/releases/tag/v1.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](requirements.txt)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-6e7781)](LICENSE)

[Try it online](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal) · [Quick start](#quick-start) · [Official and ours](#official-and-our-model-side-by-side) · [Results](#results-and-limits) · [Scores](#scores-on-cuhk-cr1) · [한국어](#한국어) · [繁體中文](#繁體中文)

</div>

This is a PyTorch demo of **EMRDM**, a diffusion model for **satellite image cloud removal** ([Liu et al., CVPR 2025](https://arxiv.org/abs/2503.23717)). I trained the model again from scratch on the CUHK-CR1 thin cloud dataset. The trained weights are included, and you do not need a GPU.

The page compares the **official** model (the authors' weights) with **our** reproduction, side by side and with the same noise. You can also [try it online](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal) without installing anything.

<p align="center">
  <img src="docs/emrdm-cloud-removal-demo-screenshot.jpg" width="720" alt="Cloud removal demo in the browser: the official EMRDM and our reproduction side by side on a cloudy Sentinel-2 image of Taipei, each with three photos">
</p>

*Comparison 2 in Taipei. Both sides also use the authors' 3-photo model (see [below](#official-and-our-model-side-by-side)).*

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
2. Choose a comparison and press **Remove clouds**. A single run of one model takes about 8 seconds on an Apple M5, or 26 seconds with 3 photos. "Mean of 4" takes four times as long.
3. Drag the handle in **Result · before/after** to compare.

The first install has only our model. To see both models side by side, download the authors' weights too and restart the demo:

```bash
.venv/bin/python get_weights.py --official
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

While the model works, the page shows that the AI is running, the current step and the time left:

<p align="center">
  <img src="docs/emrdm-cloud-removal-demo-ai-running.jpg" width="560" alt="The demo while the AI is running: the official EMRDM at step 3 of 4 and our model waiting, both from the same noise">
</p>

### Use your own satellite image

Upload a color (RGB) image as PNG or JPG. Add the near-infrared (NIR) image of the same scene if you have it. The model was trained with NIR, so results without it are unreliable. Without a NIR image only comparison 1 can run. Images are cropped to a square and resized to 256×256.

Your images stay on your computer. The server only listens on 127.0.0.1.

## Official and our model, side by side

Each comparison runs two models with the same input and the same noise.

| Comparison | What both models read | Weights to download |
|---|---|---|
| **1. EMRDM** | one photo, color only: the near-infrared band is replaced by the brightness of the photo | `--official`, 626 MB |
| **2. EMRDM + 3 photos** | RGB + NIR from three dates (Taipei, Yunlin, Zhongli) | `--official --three`, 3 GB |
| **3. EMRDM + NIR** | one photo, RGB + NIR: the setting of the paper | `--official`, 626 MB |

![Official EMRDM and our reproduction in three comparisons for Taipei, Zhongli and Yunlin: color only, with three photos, and with near-infrared](docs/official-and-reproduced-emrdm-three-comparisons.jpg)

PSNR in dB under thick cloud, average of four noise seeds (exploratory, three places). The clear photo used for the scores is from another date.

| Place | Cloudy photo | One color | 1. Official | 1. Ours | 2. Official | 2. Ours | 3. Official | 3. Ours | 3 photos alone |
|---|---|---|---|---|---|---|---|---|---|
| Taipei | 13.9 | 22.3 | 22.4 | 22.7 | 25.9 | 25.6 | 22.3 | 22.4 | 27.0 |
| Yunlin | 19.1 | 24.9 | 22.9 | 23.1 | 26.1 | 25.9 | 22.4 | 22.6 | 26.4 |
| Zhongli | 12.3 | 23.2 | 22.0 | 22.2 | 26.6 | 26.4 | 21.6 | 21.1 | 27.0 |

- **The two models are close.** Before the test I set a rule: less than 0.5 dB apart in all three places. Comparisons 1 and 2 pass. Comparison 3 just misses it, with 0.504 dB in Zhongli.
- **One photo is not enough under thick cloud.** In comparisons 1 and 3, both models score about the same as or lower than painting the clouds with one color.
- **NIR did not raise these scores.** Thick cloud hides the ground from near-infrared too.
- **NIR helps under thin cloud.** On 38 CUHK-CR1 test photos that were not in the training data, it added 3.4 dB to the official model and 3.3 dB to ours. Both models were trained with NIR, so this does not show how good a model trained without it would be.
- **Comparison 2 is my own combination**, with no new training. The one-photo model cleans the cloudy parts of three photos, then the authors' 3-photo model joins them. Both sides use the same 3-photo model, and that model alone scored higher.

The online version gives the same pictures: no pixel value differed by more than 1 of 255 levels on the example places (Chrome on an Apple M5, single runs). The test scripts are in its [`tools/`](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal/tree/main/tools) folder.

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

### A later model, not in this demo

I then trained on CUHK-CR2 (thick clouds) first and on CUHK-CR1 after that, with the same 22,500 updates. On the 114 images without duplicates, two training runs scored 26.224 and 26.185 dB. Three runs of the first recipe scored 26.060 to 26.110 dB. The average gain is +0.114 dB (95% interval +0.061 to +0.165).

- The score on all 134 images did not rise (-0.013 dB). The new models score about 1 dB lower on the 16 copies of training images.
- They use more training data than the paper, so this does not show that they are better than the paper's model.
- **The weights in this repository are the first model** (seed 3407), not the later one.

### Other models: photo + radar and 3 photos alone (optional, exploratory)

The authors also released two models that read more than one photo. The demo can run them on the included places.

| Model | Extra input | Places | Download |
|---|---|---|---|
| Photo + radar (SEN12MS-CR weights) | a Sentinel-1 radar image and 13 bands | all four | `get_weights.py --radar`, 626 MB |
| 3 photos (Sen2_MTC_New weights) | two more photos from other dates | Taipei, Yunlin, Zhongli | `get_weights.py --three`, 2.4 GB |

These are small tests, not proof that thick clouds can be removed. In my check the radar model cleared only semi-transparent cloud, and radar from another place scored almost the same. Both are the authors' weights, not trained by me.

![Three-date satellite cloud removal in Taipei, Yunlin and Zhongli: three cloudy Sentinel-2 dates, the 3-photo EMRDM result and a clear photo](docs/sentinel-2-three-date-cloud-removal.jpg)

*Results of the authors' 3-photo model. The clear photo is from another date and was not given to the model.*

Scores of the 3-photo model under thick clouds (PSNR in dB, average of four noise seeds, Sentinel-2 L2A photos):

| Input | Taipei | Yunlin | Zhongli |
|---|---|---|---|
| Cloudy photo, no model | 13.89 | 19.10 | 12.35 |
| Clouds painted with the average color, no model | 22.34 | 24.89 | 23.18 |
| **Three dates, RGB + NIR** | 27.02 | 26.39 | 27.05 |
| The same cloudy photo three times | 23.09 | 28.31 | 24.07 |
| Three dates, red band instead of NIR | 26.45 | 26.11 | 26.98 |

- The model scores 7 to 15 dB above the cloudy photo, but painting the clouds with one color already adds 6 to 11 dB.
- The extra dates helped in Taipei and Zhongli, but not in Yunlin.
- This test does not show that the gain comes from NIR. That would need a model trained without it.
- With photos not corrected for the atmosphere (L1C), only Taipei passed the rule I set in advance. That rule also asked the model to beat the radar model.

## How it works

The model has 39.13 million parameters and reads four bands: red, green, blue and near-infrared. It starts from the cloudy image with random noise added and moves to a cloud-free image in four steps. The page shows every step while it is computed.

| File | Content |
|---|---|
| `demo/app.py`, `demo/engine.py`, `demo/static/` | Local web page and server (Python standard library only) |
| `emrdm_network.py`, `emrdm_inference.py` | Network and sampler |
| `emrdm_sar.py`, `emrdm_mtc.py`, `demo/extra_models.py` | The optional radar and 3-photo models |
| `demo/combine.py` | EMRDM + 3 photos: the one-photo model first, then the 3-photo model |
| `demo/extra_inputs/` | Prepared Sentinel-1 and Sentinel-2 inputs, with the Sentinel-2 scene classes of the three dates |
| `image_io.py` | Image loading for the CUHK-CR1 format |
| `get_weights.py` | Downloads the weights and checks their SHA-256 |

**Tested on** macOS on an Apple M5 with Python 3.11, using the GPU (MPS) and the CPU. Windows, Linux and NVIDIA GPUs should work but have not been tested. Set `EMRDM_DEVICE=cpu` if the GPU causes problems.

## 한국어

**위성사진 구름 제거 데모**입니다. CVPR 2025 논문 EMRDM을 CUHK-CR1 데이터셋으로 처음부터 다시 학습해 재현했고, 학습한 가중치도 함께 제공합니다. 위의 명령어 세 줄을 실행하면 브라우저에서 바로 쓸 수 있고, GPU가 없어도 됩니다. 옅은 구름은 일부 걷히지만 두꺼운 구름은 남습니다.

화면에서는 **공식 모델**과 **직접 학습한 모델**을 같은 노이즈로 나란히 비교합니다. 비교는 세 가지입니다: ① 사진 1장(색만), ② 날짜가 다른 사진 3장, ③ 사진 1장 + 근적외선(논문과 같은 조건). 설치 없이 [온라인 데모](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal)로도 볼 수 있습니다.

## 繁體中文

這是**衛星影像去雲**的示範程式。我用 CUHK-CR1 資料集從頭訓練，重現了 CVPR 2025 論文 EMRDM，並附上訓練好的權重。執行上面三行指令，就能在瀏覽器中使用，不需要 GPU。薄雲可以去除一部分，但厚雲仍會留下。

頁面會用相同的雜訊，並排比較**官方模型**和**我重新訓練的模型**。共有三組比較：① 一張影像（只有顏色）、② 三個日期的影像、③ 一張影像加近紅外光（與論文相同的設定）。不用安裝，也可以使用[線上示範](https://huggingface.co/spaces/jamessung/emrdm-cloud-removal)。

## About

A student project by [Suhan Sung](https://jamessung644.github.io/mypage/), an exchange student at National Central University (Taiwan) from Kangwon National University (Korea). It is not an official project of either university or of the EMRDM authors.

## License and credits

- **Code:** AGPL-3.0, the same license as EMRDM. `emrdm_network.py`, `emrdm_inference.py`, `emrdm_sar.py` and `emrdm_mtc.py` are adapted from [Ly403/EMRDM](https://github.com/Ly403/EMRDM), commit `257d2a1`. Changes: the code was reduced to single-image inference, and the NATTEN attention was rewritten in plain PyTorch so that it runs without CUDA.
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
