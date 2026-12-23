<p align="center">
  <h1 align="center">Image Matching WebUI</h1>
  <p align="center"><strong>Interactive Gradio Workbench, Python SDK &amp; REST API for SOTA Image Matching</strong></p>
</p>

<div align="center">
  <a target="_blank" href="https://huggingface.co/spaces/Realcat/image-matching-webui"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue" alt="HF Space"></a>
  <a target="_blank" href="https://pypi.org/project/imcui"><img alt="PyPI - Version" src="https://img.shields.io/pypi/v/imcui?style=flat&logo=pypi&label=imcui"></a>
  <a target="_blank" href="https://hub.docker.com/r/vincentqin/image-matching-webui"><img alt="Docker Image Version" src="https://img.shields.io/docker/v/vincentqin/image-matching-webui?sort=date&arch=amd64&logo=docker&label=docker"></a>
  <a target="_blank" href="https://pepy.tech/projects/imcui"><img src="https://static.pepy.tech/badge/imcui" alt="PyPI Downloads"></a>
  <a target="_blank" href="https://github.com/Vincentqyw/image-matching-webui/actions/workflows/release.yml"><img src="https://github.com/Vincentqyw/image-matching-webui/actions/workflows/release.yml/badge.svg" alt="PyPI Release"></a>
  <a target="_blank" href="https://vincentqyw.github.io/image-matching-webui/"><img alt="Docs & Usage Stats" src="https://img.shields.io/badge/Docs%20%26-Usage%20Stats-0284c7"></a>
  <a target="_blank" href="https://deepwiki.com/Vincentqyw/image-matching-webui"><img src="https://img.shields.io/badge/DeepWiki-imcui-blue.svg" alt="DeepWiki"></a>
</div>

<p align="center">
  <a href="#demo">Demo</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#python-sdk--rest-api">Python SDK &amp; API</a> ·
  <a href="#command-line-interface">CLI</a> ·
  <a href="#supported-algorithms">Algorithms</a> ·
  <a href="https://vincentqyw.github.io/image-matching-webui/guide.html">Docs</a>
</p>

---

## Overview

**Image Matching WebUI (`imcui`)** provides an interactive Gradio workbench, Python SDK, and FastAPI / Ray Serve REST API to run and compare **40+ state-of-the-art sparse, semi-dense, and dense image matching algorithms** (**66+ enabled presets**).

### Key Features
- **Unified Model Zoo**: Compare sparse pipelines (`DISK + LightGlue`, `SuperPoint + LightGlue`, `ALIKED + LightGlue`, `XFeat + LightGlue`, `RaCo + LightGlue`, `FlexGlue`, `RIPE++`, `RDD`, `LiftFeat`) and dense/end-to-end matchers (`RoMa`, `RoMaV2`, `LoMa`, `MINIMA`, `EfficientLoFTR`, `MASt3R`, `DUSt3R`, `XoFTR`, `GlueStick`) in one interface.
- **Curated Challenge Galleries**: Built-in **HardMatch**, **Fisheye**, and **Classic Sacre Coeur** galleries downloaded automatically on demand.
- **Geometric Verification & Warping**: Interactive RANSAC filtering via OpenCV (`USAC_MAGSAC`, `RANSAC`, `PROSAC`, etc.) and `poselib`, with Fundamental & Homography estimation and warped-pair alignment preview.
- **Fast Visualization & Memory-Aware Cache**: OpenCV-accelerated rendering paired with a GPU/CPU LRU model cache (`ModelCache`) to avoid OOM and keep interaction snappy.
- **Python SDK & REST API**: Match images in a few lines with `ImageMatchingAPI("disk+lightglue")` or serve `/v1/match`, `/v1/match/base64`, `/v1/extract`, and `/v1/matchers` via FastAPI or Ray Serve.

**Try online & explore docs:**
- 🤗 **[Hugging Face Space](https://huggingface.co/spaces/Realcat/image-matching-webui)** — interactive online demo (ZeroGPU)
- 📊 **[Documentation & Live Usage Stats](https://vincentqyw.github.io/image-matching-webui/)** — User Guide, API Reference, and anonymous Space matcher leaderboard *(counts matcher key & name only — no images, IPs, or user identifiers)*

---

## Demo

![Image Matching WebUI Walkthrough](assets/demo.gif)

Watch the full HD walkthrough video in [`assets/video.mp4`](assets/video.mp4).

![Image Matching WebUI Interface](assets/gui.jpg)

---

## Quick Start

> Requires **Python 3.10–3.12** (`>=3.10,<3.13`).

### 1. Install via pip (Recommended)

```bash
pip install imcui
imcui
```

### 2. Install from Source

```bash
git clone --recursive https://github.com/Vincentqyw/image-matching-webui.git
cd image-matching-webui
conda env create -f environment.yaml
conda activate imcui
pip install -e .
python app.py
```

### 3. Docker Compose ([Docker Hub](https://hub.docker.com/r/vincentqin/image-matching-webui))

```bash
docker pull vincentqin/image-matching-webui:latest

# Gradio WebUI (http://localhost:7860)
docker-compose up webui

# REST API + Swagger UI (http://localhost:8001/docs)
docker-compose up api
```

<details>
<summary>More Docker Compose commands</summary>

```bash
docker-compose up --build webui   # Build and start WebUI
docker-compose up -d webui        # Run in background
docker-compose logs -f webui      # Follow logs
docker-compose stop webui         # Stop service
docker-compose down               # Remove containers
```

</details>

Then open `http://localhost:7860` for the WebUI, or `http://localhost:8001/docs` for the interactive API docs.

---

## Python SDK & REST API

See [docs/API.md](docs/API.md) or the online **[API Reference](https://vincentqyw.github.io/image-matching-webui/api.html)** for full details.

### Python SDK

```python
import cv2
from imcui.api import ImageMatchingAPI

api = ImageMatchingAPI("disk+lightglue", device="cuda", max_keypoints=2048)
img0 = cv2.imread("tests/data/02928139_3448003521.jpg")[:, :, ::-1]
img1 = cv2.imread("tests/data/17295357_9106075285.jpg")[:, :, ::-1]

pred = api.match(img0, img1, ransac=True)
print("Raw:", len(pred["mkeypoints0_orig"]), "RANSAC:", len(pred["mmkeypoints0_orig"]))
api.visualize(log_path="experiments/demo")
```

### REST API Server (FastAPI + Optional Ray Serve)

```bash
# Single-process FastAPI server (default: http://0.0.0.0:8001, Swagger at /docs)
python -m imcui.api.server

# Multi-replica Ray Serve cluster
python -m imcui.api.server --backend ray --config imcui/config/api.yaml
```

Query via `curl` or `ImageMatchingClient`:

```bash
curl -X POST "http://127.0.0.1:8001/v1/match?matcher=disk%2Blightglue&ransac=true" \
  -F "image0=@tests/data/02928139_3448003521.jpg" \
  -F "image1=@tests/data/17295357_9106075285.jpg"
```

```python
from imcui.api.client import ImageMatchingClient

client = ImageMatchingClient("http://127.0.0.1:8001")
res = client.match(
    "tests/data/02928139_3448003521.jpg",
    "tests/data/17295357_9106075285.jpg",
    matcher="disk+lightglue",
)
```

> `railway.toml` is preconfigured to deploy the REST API server via `python -m imcui.api.server`.

---

## Command Line Interface

```bash
imcui                          # Launch WebUI with defaults (0.0.0.0:7860)
imcui -s 127.0.0.1 -p 8080     # Custom host and port
imcui -c path/to/app.yaml      # Custom matcher config
imcui --download-examples      # Pre-download HardMatch, Fisheye & Classic galleries
imcui --version                # Show installed imcui version
```

<details>
<summary>All CLI options &amp; config resolution order</summary>

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--server-name` | `-s` | `0.0.0.0` | Hostname or IP address to bind the server to |
| `--server-port` | `-p` | `7860` | Port number to run the WebUI server on |
| `--config` | `-c` | Auto-detected | Path to custom configuration YAML file |
| `--example-data-root` | `-d` | User cache | Root directory for Classic example datasets |
| `--download-examples` | | `False` | Download HardMatch, Fisheye, and Classic galleries and exit |
| `--verbose` | `-v` | `False` | Enable verbose startup logs |
| `--version` | | | Show version information and exit |

**Config resolution order:** `--config` → `./app.yaml` → `./config/app.yaml` → package default (`imcui/config/app.yaml`).

</details>

---

## Supported Algorithms

| Algorithm        | Supported | Conference/Journal | Year | GitHub Link |
|------------------|-----------|--------------------|------|-------------|
| FlexGlue       | ✅ | ARXIV   | 2026 | [Link](https://github.com/cvg/FlexGlue) |
| LoMa           | ✅ | ECCV    | 2026 | [Link](https://github.com/davnords/LoMa) |
| RaCo           | ✅ | 3DV     | 2026 | [Link](https://github.com/cvg/RaCo) |
| REDI-Match     | ✅ | ARXIV   | 2026 | [Link](https://github.com/YinjiGe/REDI-Match) |
| RIPE++         | ✅ | ECCV    | 2026 | [Link](https://github.com/fraunhoferhhi/RIPEpp) |
| DaD            | ✅ | ARXIV   | 2025 | [Link](https://github.com/Parskatt/dad) |
| LiftFeat       | ✅ | ICRA    | 2025 | [Link](https://github.com/lyp-deeplearning/LiftFeat) |
| RDD            | ✅ | CVPR    | 2025 | [Link](https://github.com/xtcpete/rdd) |
| RIPE           | ✅ | ICCV    | 2025 | [Link](https://github.com/fraunhoferhhi/RIPE) |
| RoMaV2         | ✅ | ARXIV   | 2025 | [Link](https://github.com/Parskatt/RoMaV2) |
| SE2-LoFTR      | ✅ | 3DV     | 2025 | [Link](https://github.com/abharadwaj-1234/SE2-LoFTR) |
| DeDoDe         | ✅ | 3DV     | 2024 | [Link](https://github.com/Parskatt/DeDoDe) |
| DUSt3R         | ✅ | CVPR    | 2024 | [Link](https://github.com/naver/dust3r) |
| EfficientLoFTR | ✅ | CVPR    | 2024 | [Link](https://github.com/zju3dv/efficientloftr) |
| GIM            | ✅ | ICLR    | 2024 | [Link](https://github.com/xuelunshen/gim) |
| MASt3R         | ✅ | CVPR    | 2024 | [Link](https://github.com/naver/mast3r) |
| Mickey         | ❌ | CVPR    | 2024 | [Link](https://github.com/nianticlabs/mickey) |
| MINIMA         | ✅ | ARXIV   | 2024 | [Link](https://github.com/LSXI7/MINIMA) |
| OmniGlue       | ✅ | CVPR    | 2024 | [Link](https://github.com/Vincentqyw/omniglue-onnx) |
| RoMa           | ✅ | CVPR    | 2024 | [Link](https://github.com/Parskatt/RoMa) |
| XFeat          | ✅ | CVPR    | 2024 | [Link](https://github.com/verlab/accelerated_features) |
| XoFTR          | ✅ | CVPR    | 2024 | [Link](https://github.com/OnderT/XoFTR) |
| ALIKED         | ✅ | ICCV    | 2023 | [Link](https://github.com/Shiaoming/ALIKED) |
| ASTR           | ❌ | CVPR    | 2023 | [Link](https://github.com/ASTR2023/ASTR) |
| ConvMatch      | ❌ | AAAI    | 2023 | [Link](https://github.com/SuhZhang/ConvMatch) |
| DarkFeat       | ✅ | AAAI    | 2023 | [Link](https://github.com/THU-LYJ-Lab/DarkFeat) |
| DeepLSD        | ❌ | CVPR    | 2023 | [Link](https://github.com/cvg/DeepLSD) |
| DKM            | ✅ | CVPR    | 2023 | [Link](https://github.com/Parskatt/DKM) |
| GlueStick      | ✅ | ICCV    | 2023 | [Link](https://github.com/cvg/GlueStick) |
| IMP            | ✅ | CVPR    | 2023 | [Link](https://github.com/feixue94/imp-release) |
| LightGlue      | ✅ | ICCV    | 2023 | [Link](https://github.com/cvg/LightGlue) |
| MatchFormer    | ✅ | ARXIV   | 2023 | [Link](https://github.com/jamycheung/MatchFormer) |
| NCMNet         | ❌ | CVPR    | 2023 | [Link](https://github.com/xinliu29/NCMNet) |
| SEM            | ❌ | CVPR    | 2023 | [Link](https://github.com/SEM2023/SEM) |
| SFD2           | ✅ | CVPR    | 2023 | [Link](https://github.com/feixue94/sfd2) |
| SphereGlue     | ✅ | CVPRW   | 2023 | [Link](https://github.com/vishalsharbidar/SphereGlue) |
| TopicFM        | ✅ | AAAI    | 2023 | [Link](https://github.com/TruongKhang/TopicFM) |
| ALIKE          | ✅ | TMM     | 2022 | [Link](https://github.com/Shiaoming/ALIKE) |
| ASpanFormer    | ✅ | ECCV    | 2022 | [Link](https://github.com/Vincentqyw/ml-aspanformer) |
| LANet          | ✅ | ACCV    | 2022 | [Link](https://github.com/wangch-g/lanet) |
| REKD           | ❌ | CVPR    | 2022 | [Link](https://github.com/bluedream1121/REKD) |
| CoTR           | ❌ | ICCV    | 2021 | [Link](https://github.com/ubc-vision/COTR) |
| LineTR         | ❌ | RA-L    | 2021 | [Link](https://github.com/yosungho/LineTR) |
| LoFTR          | ✅ | CVPR    | 2021 | [Link](https://github.com/zju3dv/LoFTR) |
| RoRD           | ✅ | IROS    | 2021 | [Link](https://github.com/UditSinghParihar/RoRD) |
| SGMNet         | ✅ | ICCV    | 2021 | [Link](https://github.com/vdvchen/SGMNet) |
| SOLD2          | ❌ | CVPR    | 2021 | [Link](https://github.com/cvg/SOLD2) |
| DISK           | ✅ | NeurIPS | 2020 | [Link](https://github.com/cvlab-epfl/disk) |
| LISRD          | ✅ | ECCV    | 2020 | [Link](https://github.com/rpautrat/LISRD) |
| SuperGlue      | ✅ | CVPR    | 2020 | [Link](https://github.com/magicleap/SuperGluePretrainedNetwork) |
| D2Net          | ✅ | CVPR    | 2019 | [Link](https://github.com/Vincentqyw/d2-net) |
| Key.Net        | ❌ | ICCV    | 2019 | [Link](https://github.com/axelBarroso/Key.Net) |
| OANet          | ❌ | ICCV    | 2019 | [Link](https://github.com/zjhthu/OANet) |
| R2D2           | ✅ | NeurIPS | 2019 | [Link](https://github.com/naver/r2d2) |
| SOSNet         | ✅ | CVPR    | 2019 | [Link](https://github.com/scape-research/SOSNet) |
| SuperPoint     | ✅ | CVPRW   | 2018 | [Link](https://github.com/magicleap/SuperPointPretrainedNetwork) |
| HardNet        | ✅ | NeurIPS | 2017 | [Link](https://github.com/DagnyT/hardnet) |
| SIFT           | ✅ | IJCV    | 2004 | [Link](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html) |

---

## Development & Contributing

- **Architecture & Extending**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [CLAUDE.md](CLAUDE.md), and `.claude/skills/integrate-matcher/SKILL.md`.
- **Model Template**: Implement a `BaseModel` wrapper following [`imcui/hloc/extractors/example.py`](imcui/hloc/extractors/example.py), register it in [`imcui/hloc/configs/extractors.py`](imcui/hloc/configs/extractors.py) / [`imcui/hloc/configs/matchers.py`](imcui/hloc/configs/matchers.py), and add an entry to `matcher_zoo` in `imcui/config/app.yaml`.
- **Checkpoints**: Hosted on Hugging Face at [Realcat/imcui_checkpoints](https://huggingface.co/Realcat/imcui_checkpoints).

<details>
<summary>Git submodules &amp; pre-commit commands</summary>

```bash
# Initialize / update submodules
git submodule update --init --recursive
git submodule update --remote

# Add a new submodule
git submodule add https://github.com/cvg/GlueStick.git imcui/third_party/GlueStick

# Run lints & formatting
pre-commit run -a
```

</details>

### Roadmap
- [x] `pip install imcui` and `imcui` CLI
- [x] CPU CI & unit tests
- [x] Webcam & clipboard image input
- [x] RANSAC geometric verification & warped-pair preview
- [x] GPU/CPU memory-aware model LRU cache
- [x] FastAPI + Ray Serve REST API & Python SDK
- [ ] Pre-matching orientation detection ([deep-image-orientation-angle-detection](https://github.com/pidahbus/deep-image-orientation-angle-detection))
- [ ] Export matches to COLMAP ([#6](https://github.com/Vincentqyw/image-matching-webui/issues/6))

---

## Contributors

<a href="https://github.com/Vincentqyw/image-matching-webui/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Vincentqyw/image-matching-webui" />
</a>

## Resources
- [Documentation & Live Matcher Usage](https://vincentqyw.github.io/image-matching-webui/)
- [Image Matching: Local Features & Beyond](https://image-matching-workshop.github.io)
- [Long-term Visual Localization](https://www.visuallocalization.net)

## Acknowledgement

This project is built upon [Hierarchical-Localization (hloc)](https://github.com/cvg/Hierarchical-Localization). We thank all upstream authors and contributors for making their algorithms open source.
