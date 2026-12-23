"""Unit and integration tests for imcui.api (Python API, FastAPI server, and client)."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from imcui.api import (
    ImageMatchingAPI,
    decode_base64_to_image,
    to_base64_nparray,
)
from imcui.api.client import ImageMatchingClient, encode_image_to_base64
from imcui.api.server import create_app

ROOT = Path(__file__).parents[1]
IMG0_PATH = ROOT / "tests" / "data" / "02928139_3448003521.jpg"
IMG1_PATH = ROOT / "tests" / "data" / "17295357_9106075285.jpg"


def _sift_conf() -> dict:
    return ImageMatchingAPI.resolve_matcher_config("sift")


def test_python_api_sift_match_and_visualize(tmp_path):
    conf = _sift_conf()
    original_conf_snapshot = repr(conf)
    api = ImageMatchingAPI(conf=conf, device="cpu", max_keypoints=512)
    # Caller dict must not be mutated
    assert repr(conf) == original_conf_snapshot

    img0 = cv2.imread(str(IMG0_PATH))[:, :, ::-1]
    img1 = cv2.imread(str(IMG1_PATH))[:, :, ::-1]
    pred = api.match(img0, img1)

    assert "keypoints0_orig" in pred
    assert "mkeypoints0_orig" in pred
    assert "mmkeypoints0_orig" in pred
    assert "geom_info" in pred

    figs = api.visualize(log_path=tmp_path)
    assert set(figs) == {"keypoints", "matches_raw", "matches_ransac"}
    for key in figs:
        assert isinstance(figs[key], np.ndarray)
        assert figs[key].ndim == 3
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_python_api_input_normalization_and_extract():
    api = ImageMatchingAPI.from_matcher("sift", device="cpu", max_keypoints=256)

    # Float [0, 1] and RGBA images should normalize cleanly
    img0_float = (cv2.imread(str(IMG0_PATH))[:, :, ::-1] / 255.0).astype(np.float32)
    img1_rgb = cv2.imread(str(IMG1_PATH))[:, :, ::-1]
    h1, w1 = img1_rgb.shape[:2]
    img1_rgba = np.dstack(
        [
            img1_rgb,
            np.full((h1, w1, 1), 255, dtype=np.uint8),
        ]
    )
    pred = api(img0_float, img1_rgba)
    assert len(pred["keypoints0_orig"]) > 0

    # Per-call overrides on the Python SDK must not leak to subsequent calls
    pred_small = api.match(img0_float, img1_rgba, max_keypoints=40, ransac=False)
    assert len(pred_small["keypoints0_orig"]) <= 40
    assert "mmkeypoints0_orig" not in pred_small
    pred_default = api.match(img0_float, img1_rgba)
    assert len(pred_default["keypoints0_orig"]) > 40

    # Direct string matcher key works in ImageMatchingAPI("sift")
    api_str = ImageMatchingAPI("sift", device="cpu", max_keypoints=64)
    assert len(api_str.match(img0_float, img1_rgba)["keypoints0_orig"]) <= 64

    feat = api.extract(img0_float, max_keypoints=128, binarize=True)
    assert "keypoints_orig" in feat
    assert feat["descriptors"].dtype == np.uint8
    assert feat["descriptors"].shape[0] <= 128


def test_python_api_errors():
    with pytest.raises(ValueError, match="Unknown matcher"):
        ImageMatchingAPI.from_matcher("nonexistent_matcher_xyz", device="cpu")

    api = ImageMatchingAPI.from_matcher("sift", device="cpu")
    with pytest.raises(RuntimeError, match="Call forward"):
        api.visualize()

    with pytest.raises(ValueError, match="non-empty"):
        ImageMatchingAPI(conf={}, device="cpu")


def test_base64_decoding_and_validation():
    b64 = encode_image_to_base64(IMG0_PATH)
    pil_img = decode_base64_to_image(f"data:image/png;base64,{b64}")
    arr = to_base64_nparray(b64)
    assert pil_img.size[0] > 0
    assert arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8

    with pytest.raises(Exception):
        to_base64_nparray("not-valid-base64!!!")


def test_fastapi_server_endpoints():
    app = create_app(conf=_sift_conf(), device="cpu", lazy_load=False)
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["docs"] == "/docs"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["device"] == "cpu"
        assert "__default__" in health["loaded_matchers"]

        ver_resp = client.get("/version")
        assert ver_resp.status_code == 200
        assert "version" in ver_resp.json()

        matchers_resp = client.get("/v1/matchers")
        assert matchers_resp.status_code == 200
        matchers_body = matchers_resp.json()
        assert matchers_body["count"] >= 40
        assert any(m["key"] == "sift" for m in matchers_body["matchers"])

        # Multipart /v1/match
        with open(IMG0_PATH, "rb") as f0, open(IMG1_PATH, "rb") as f1:
            match_resp = client.post(
                "/v1/match",
                files={
                    "image0": ("img0.jpg", f0, "image/jpeg"),
                    "image1": ("img1.jpg", f1, "image/jpeg"),
                },
                params={"ransac": True, "max_keypoints": 300},
            )
        assert match_resp.status_code == 200
        match_data = match_resp.json()
        assert match_data["num_raw_matches"] > 0
        assert "geom_info" in match_data
        assert "image0_orig" not in match_data

        # JSON /v1/match/base64
        b64_0 = encode_image_to_base64(IMG0_PATH)
        b64_1 = encode_image_to_base64(IMG1_PATH)
        b64_resp = client.post(
            "/v1/match/base64",
            json={"image0": b64_0, "image1": b64_1, "ransac": False},
        )
        assert b64_resp.status_code == 200
        assert b64_resp.json()["num_raw_matches"] > 0

        # /v1/extract with empty max_keypoints + legacy C++ client metadata fields
        extract_resp = client.post(
            "/v1/extract",
            json={
                "data": [b64_0],
                "binarize": True,
                "timestamps": ["0"],
                "image_hw": [[480, 640]],
                "rotates": [0.0],
                "scales": [1.0],
            },
        )
        assert extract_resp.status_code == 200
        extracted = extract_resp.json()
        assert len(extracted) == 1
        assert "keypoints_orig" in extracted[0]
        assert "image_orig" not in extracted[0]

        # Empty data -> 400
        bad_extract = client.post("/v1/extract", json={"data": []})
        assert bad_extract.status_code == 400

        # Unknown matcher -> 400
        bad_matcher = client.post(
            "/v1/match/base64",
            json={"image0": b64_0, "image1": b64_1, "matcher": "unknown_algo"},
        )
        assert bad_matcher.status_code == 400


def test_python_client_against_fastapi():
    app = create_app(conf=_sift_conf(), device="cpu", lazy_load=False)
    with TestClient(app) as tc:
        client = ImageMatchingClient(base_url="http://testserver", session=tc)
        assert client.health()["status"] == "ok"
        assert "version" in client.version()
        assert client.list_matchers()["count"] >= 40

        res = client.match(IMG0_PATH, IMG1_PATH, max_keypoints=256)
        assert isinstance(res["keypoints0_orig"], np.ndarray)
        assert res["num_raw_matches"] > 0

        res_b64 = client.match_base64(IMG0_PATH, IMG1_PATH, ransac=True)
        assert isinstance(res_b64["mkeypoints0_orig"], np.ndarray)

        feats = client.extract([IMG0_PATH], max_keypoints=[100], binarize=True)
        assert len(feats) == 1
        assert len(feats[0]["keypoints_orig"]) <= 100


def test_fastapi_dynamic_matcher_and_config_isolation():
    app = create_app(conf=_sift_conf(), device="cpu", lazy_load=True)
    with TestClient(app) as tc:
        b64_0 = encode_image_to_base64(IMG0_PATH)
        b64_1 = encode_image_to_base64(IMG1_PATH)

        # Dynamically load 'sift' by key and override max_keypoints for one call
        r1 = tc.post(
            "/v1/match/base64",
            json={
                "image0": b64_0,
                "image1": b64_1,
                "matcher": "sift",
                "max_keypoints": 50,
                "include_images": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["matcher"] == "sift"
        assert "image0_orig" in d1
        assert len(d1["keypoints0_orig"]) <= 50

        # Subsequent call without max_keypoints override must not stay clamped to 50
        r2 = tc.post(
            "/v1/match/base64",
            json={"image0": b64_0, "image1": b64_1, "matcher": "sift"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert len(d2["keypoints0_orig"]) > 50


def test_viz_handles_2d_confidence_and_empty_keypoints():
    from imcui.ui.viz import display_keypoints, draw_matches_core

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    mk0 = np.array([[10.0, 20.0], [30.0, 40.0]])
    mk1 = np.array([[15.0, 25.0], [35.0, 45.0]])
    # OmniGlue and similar matchers emit (N, 1) confidence arrays
    out = draw_matches_core(
        mk0, mk1, img, img, np.array([[0.9], [0.4]]), titles=["0", "1"]
    )
    assert out.ndim == 3 and out.shape[2] == 3
    empty = display_keypoints(
        {
            "image0_orig": img,
            "image1_orig": img,
            "keypoints0_orig": np.empty((0, 2)),
            "keypoints1_orig": mk1,
        }
    )
    assert empty.ndim == 3 and empty.shape[2] == 3
