# API Reference

IMCUI provides an in-process **Python SDK** (`ImageMatchingAPI`), a **FastAPI / Ray Serve REST API** (`imcui.api.server`), and a lightweight **Python HTTP Client** (`ImageMatchingClient`).

---

## 1. Python SDK (`ImageMatchingAPI`)

### Quick Start

Pass any enabled `matcher_zoo` key from `imcui/config/app.yaml` directly to `ImageMatchingAPI` (or pass a custom config dict):

```python
import cv2
from imcui.api import ImageMatchingAPI

# Load any enabled sparse or dense matcher by key (defaults to "disk+lightglue")
api = ImageMatchingAPI("disk+lightglue", device="cuda", max_keypoints=2048)

img0 = cv2.imread("tests/data/02928139_3448003521.jpg")[:, :, ::-1]  # RGB uint8
img1 = cv2.imread("tests/data/17295357_9106075285.jpg")[:, :, ::-1]

# Match + RANSAC geometric verification (per-call overrides are isolated)
pred = api.match(img0, img1, ransac=True, max_keypoints=2048)

print("Raw matches:", len(pred["mkeypoints0_orig"]))
print("RANSAC inliers:", len(pred["mmkeypoints0_orig"]))
print("Homography:\n", pred["H"])

# Render RGB visualization arrays (and optionally save PNGs to disk)
figs = api.visualize(log_path="experiments/demo")
```

> `ImageMatchingAPI.from_matcher("disk+lightglue", config_path=...)` is also available when loading from a custom `app.yaml`, and `api(img0, img1)` is equivalent to `api.match(img0, img1)`.

### Feature Extraction Only (Sparse Matchers)

```python
api = ImageMatchingAPI("superpoint+lightglue", device="cpu")
feats = api.extract(img0, max_keypoints=1024, keypoint_threshold=0.005, binarize=False)
# Keys: keypoints, keypoints_orig, descriptors, scores, image_size, original_size, size
```

### Listing Available Matchers

```python
for key, meta in ImageMatchingAPI.available_matchers().items():
    print(f"{key:28s} -> {meta['info']['name']}")
```

---

## 2. REST API Server (`imcui.api.server`)

### Starting the Server

```bash
# Default: single-process FastAPI + Uvicorn on 0.0.0.0:8001
python -m imcui.api.server

# Custom host, port, or device
python -m imcui.api.server --host 127.0.0.1 --port 8080 --device cpu

# Or via uvicorn directly (lazy-loads default matcher on first request)
uvicorn imcui.api.server:app --host 0.0.0.0 --port 8001

# Multi-replica Ray Serve cluster (configured in imcui/config/api.yaml)
python -m imcui.api.server --backend ray --config imcui/config/api.yaml
```

Interactive OpenAPI documentation is served at:
- Swagger UI: `http://localhost:8001/docs`
- ReDoc: `http://localhost:8001/redoc`

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Service overview and discovery links |
| `GET` | `/health` | Health status, active device, default & loaded LRU matchers |
| `GET` | `/version` | API & installed `imcui` package version |
| `GET` | `/v1/matchers` | List all enabled matchers from `app.yaml` |
| `POST` | `/v1/match` | Match two uploaded image files (`multipart/form-data`) |
| `POST` | `/v1/match/base64` | Match two base64-encoded images (`application/json`) |
| `POST` | `/v1/extract` | Batch feature extraction from base64 images (`application/json`) |

### `curl` Examples

```bash
# Health check & matcher list
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/v1/matchers

# Match two images using any matcher from /v1/matchers
curl -X POST "http://127.0.0.1:8001/v1/match?matcher=disk%2Blightglue&ransac=true&max_keypoints=2048" \
  -F "image0=@tests/data/02928139_3448003521.jpg" \
  -F "image1=@tests/data/17295357_9106075285.jpg"
```

---

## 3. Python HTTP Client (`ImageMatchingClient`)

```python
from imcui.api.client import ImageMatchingClient

client = ImageMatchingClient("http://127.0.0.1:8001")
print(client.health())

# Multipart file upload
res = client.match(
    "tests/data/02928139_3448003521.jpg",
    "tests/data/17295357_9106075285.jpg",
    matcher="sift",
    ransac=True,
    max_keypoints=2048,
)
print("Raw:", res["num_raw_matches"], "RANSAC:", res["num_ransac_matches"])

# Base64 JSON (accepts file paths or RGB NumPy arrays)
res_b64 = client.match_base64(
    "tests/data/02928139_3448003521.jpg",
    "tests/data/17295357_9106075285.jpg",
    matcher="disk+lightglue",
)

# Batch feature extraction
feats = client.extract(["tests/data/02928139_3448003521.jpg"], max_keypoints=[512])
```

CLI helper:

```bash
python -m imcui.api.client --mode match \
  --image0 tests/data/02928139_3448003521.jpg \
  --image1 tests/data/17295357_9106075285.jpg \
  --matcher sift
```
