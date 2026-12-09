# Architecture & Extending IMCUI

Image Matching WebUI (`imcui`) combines a modular **Hierarchical-Localization (`hloc`)** engine with a Gradio 6 WebUI, a memory-aware model LRU cache, a Python SDK, and a FastAPI / Ray Serve REST API.

## Directory Overview

```text
imcui/
├── api/
│   ├── __init__.py       # Pydantic request schemas & base64 image helpers
│   ├── core.py           # ImageMatchingAPI (Python SDK + per-call overrides)
│   ├── server.py         # FastAPI app, MatcherPool LRU cache, and Ray Serve backend
│   ├── client.py         # ImageMatchingClient & CLI helper
│   └── test/             # C++ libcurl/OpenCV API client example
├── cli/
│   └── main.py           # Click CLI (`imcui`)
├── config/
│   ├── app.yaml          # Default matcher_zoo registry & UI defaults
│   ├── api.yaml          # REST / Ray Serve default configuration
│   └── examples.yaml     # Curated HardMatch & Fisheye galleries manifest
├── hloc/
│   ├── extractors/       # Local feature extractors (BaseModel subclasses)
│   ├── matchers/         # Sparse & dense matchers (BaseModel subclasses)
│   ├── configs/          # extractors.py & matchers.py config dictionaries
│   └── utils/            # BaseModel ABC, geometry, visualization, I/O
├── third_party/          # Pinned upstream git submodules (never edit directly)
└── ui/
    ├── app_class.py      # Gradio UI (ImageMatchingApp, AppSfmUI)
    ├── examples.py       # On-demand HuggingFace gallery downloader
    ├── modelcache.py     # GPU/CPU memory-aware LRU cache (ModelCache)
    ├── telemetry.py      # Optional anonymous HuggingFace Space run counter
    ├── utils.py          # Matching pipeline, RANSAC filtering, config validation
    └── viz.py            # Keypoint, match, and warped-pair rendering
```

## Matching Pipelines

1. **Sparse (`standalone: false`)**:
   - `extract_features.extract()` preprocesses each image and runs the `extractor` (`SuperPoint`, `DISK`, `ALIKED`, `XFeat`, `SIFT`, `RIPE++`, etc.).
   - `match_features.match_images()` pairs descriptors/keypoints with the `matcher` (`LightGlue`, `FlexGlue`, `SuperGlue`, `IMP`, `Dual-Softmax`, `NN-mutual`) and rescales coordinates back to original image dimensions.
2. **Dense / End-to-End (`standalone: true`)**:
   - `match_dense.match_images()` processes both images jointly (`RoMa`, `RoMaV2`, `LoMa`, `EfficientLoFTR`, `MASt3R`, `DUSt3R`, `GlueStick`, `MINIMA`, etc.) and returns matched keypoints or line segments in original coordinates.
3. **Geometric Verification (`filter_matches`)**:
   - Estimates both Fundamental matrix and Homography via OpenCV (`CV2_USAC_MAGSAC`, `CV2_RANSAC`, etc.) or `poselib` (`POSELIB`), filtering outliers and computing uncalibrated stereo rectification / warped-pair overlays.

## Memory-Aware Model Caching

- **WebUI (`ModelCache`)**: Monitors GPU and CPU memory capacity, automatically evicting least-recently-used models before loading new ones (`cache_key = "{matcher_key}_{model_name}"`).
- **REST API (`MatcherPool`)**: Maintains a thread-safe `OrderedDict` LRU cache of `ImageMatchingAPI` instances (`service.max_cached_models`, default `4`), while `ImageMatchingAPI._override_conf()` cleanly isolates per-request parameter overrides.

## Configuration Resolution Order

When launching via `imcui`, configuration is resolved in this order:
1. Explicit `--config <path>` CLI argument
2. `./app.yaml` in the current working directory
3. `./config/app.yaml` in the current working directory
4. Package built-in `imcui/config/app.yaml`
