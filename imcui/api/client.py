"""Python HTTP client and CLI helper for the Image Matching WebUI REST API."""

import argparse
import base64
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np
import requests

DEFAULT_ENDPOINT = os.environ.get("REMOTE_URL_RAILWAY", "http://127.0.0.1:8001")
ENDPOINT = DEFAULT_ENDPOINT
API_VERSION = f"{ENDPOINT}/version"
API_URL_MATCH = f"{ENDPOINT}/v1/match"
API_URL_EXTRACT = f"{ENDPOINT}/v1/extract"

_ARRAY_KEYS = {
    "keypoints0",
    "keypoints1",
    "keypoints0_orig",
    "keypoints1_orig",
    "mkeypoints0",
    "mkeypoints1",
    "mkeypoints0_orig",
    "mkeypoints1_orig",
    "mmkeypoints0_orig",
    "mmkeypoints1_orig",
    "mconf",
    "mmconf",
    "H",
    "original_size0",
    "original_size1",
    "new_size0",
    "new_size1",
    "scale0",
    "scale1",
}


def encode_image_to_base64(
    image_or_path: Union[str, Path, np.ndarray],
    grayscale: bool = False,
) -> str:
    """Encode an image path or RGB/grayscale NumPy array as lossless PNG base64."""
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(
            str(image_or_path), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        )
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_or_path}")
    elif isinstance(image_or_path, np.ndarray):
        img = (
            cv2.cvtColor(image_or_path, cv2.COLOR_RGB2BGR)
            if image_or_path.ndim == 3 and image_or_path.shape[2] == 3
            else image_or_path
        )
    else:
        raise TypeError(f"Unsupported image input type: {type(image_or_path).__name__}")

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def read_image(path: str, grayscale: bool = True) -> str:
    """Read an image file and return its PNG-encoded base64 string."""
    return encode_image_to_base64(path, grayscale=grayscale)


def _to_numpy_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: np.array(v) if k in _ARRAY_KEYS and isinstance(v, list) else v
        for k, v in data.items()
    }


class ImageMatchingClient:
    """Lightweight client for the IMCUI FastAPI / Ray Serve REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_ENDPOINT,
        timeout: float = 60.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _req(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = self.session.request(
            method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs
        )
        resp.raise_for_status()
        return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._req("GET", "/health")

    def version(self) -> Dict[str, Any]:
        return self._req("GET", "/version")

    def list_matchers(self) -> Dict[str, Any]:
        return self._req("GET", "/v1/matchers")

    def match(
        self,
        path0: Union[str, Path],
        path1: Union[str, Path],
        *,
        as_numpy: bool = True,
        **params: Any,
    ) -> Dict[str, Any]:
        """Match two image files via ``POST /v1/match``."""
        query = {k: v for k, v in params.items() if v is not None}
        with open(path0, "rb") as f0, open(path1, "rb") as f1:
            data = self._req(
                "POST", "/v1/match", files={"image0": f0, "image1": f1}, params=query
            )
        return _to_numpy_dict(data) if as_numpy else data

    def match_base64(
        self,
        image0: Union[str, Path, np.ndarray],
        image1: Union[str, Path, np.ndarray],
        *,
        as_numpy: bool = True,
        **params: Any,
    ) -> Dict[str, Any]:
        """Match two images via ``POST /v1/match/base64``."""
        payload = {
            "image0": encode_image_to_base64(image0),
            "image1": encode_image_to_base64(image1),
            **{k: v for k, v in params.items() if v is not None},
        }
        data = self._req("POST", "/v1/match/base64", json=payload)
        return _to_numpy_dict(data) if as_numpy else data

    def extract(
        self,
        images: Sequence[Union[str, Path, np.ndarray]],
        *,
        matcher: Optional[str] = None,
        max_keypoints: Optional[List[int]] = None,
        keypoint_threshold: Optional[float] = None,
        binarize: bool = False,
        include_images: bool = False,
    ) -> List[Dict[str, Any]]:
        """Extract local keypoints and descriptors via ``POST /v1/extract``."""
        payload = {
            "data": [encode_image_to_base64(img) for img in images],
            "max_keypoints": max_keypoints or [],
            "matcher": matcher,
            "keypoint_threshold": keypoint_threshold,
            "binarize": binarize,
            "include_images": include_images,
        }
        return self._req("POST", "/v1/extract", json=payload)


# Backward-compatible module helpers
def do_api_requests(url: str = API_URL_EXTRACT, **kwargs: Any) -> Any:
    try:
        r = requests.post(url, json=kwargs, timeout=60)
        return r.json() if r.status_code == 200 else None
    except Exception as exc:
        print(f"An error occurred: {exc}")
        return None


def send_request_match(
    path0: str, path1: str, endpoint: str = ENDPOINT
) -> Dict[str, np.ndarray]:
    try:
        return ImageMatchingClient(base_url=endpoint).match(path0, path1)
    except Exception as exc:
        print(f"An error occurred: {exc}")
        return {}


def send_request_extract(
    input_images: str, viz: bool = False, endpoint: str = ENDPOINT
) -> Optional[List[Dict[str, Any]]]:
    client = ImageMatchingClient(base_url=endpoint)
    resp = client.extract([input_images], binarize=True, include_images=viz)
    if viz and resp and "image_orig" in resp[0]:
        from ..hloc.utils.viz import plot_keypoints
        from ..ui.viz import fig2im, plot_images

        fig = plot_images(
            [np.array(resp[0]["image_orig"], dtype=np.uint8)],
            titles=["Keypoints"],
            dpi=300,
        )
        plot_keypoints([np.array(resp[0]["keypoints_orig"])])
        cv2.imwrite("demo_extract.jpg", fig2im(fig)[:, :, ::-1].copy())
    return resp


def get_api_version(endpoint: str = ENDPOINT) -> Optional[str]:
    try:
        ver = ImageMatchingClient(base_url=endpoint).version()["version"]
        print(f"API VERSION: {ver}")
        return ver
    except Exception as exc:
        print(f"An error occurred: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI client for Image Matching WebUI API."
    )
    parser.add_argument("--url", default=DEFAULT_ENDPOINT)
    parser.add_argument(
        "--mode", choices=["match", "extract", "matchers", "health"], default="match"
    )
    parser.add_argument("--image0")
    parser.add_argument("--image1")
    parser.add_argument("--matcher", default=None)
    parser.add_argument("--max-keypoints", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    client = ImageMatchingClient(base_url=args.url)
    t0 = time.time()
    if args.mode == "health":
        result: Any = client.health()
    elif args.mode == "matchers":
        result = client.list_matchers()
    elif args.mode == "extract":
        if not args.image0:
            parser.error("--image0 is required for extract mode")
        result = client.extract(
            [args.image0],
            matcher=args.matcher,
            max_keypoints=[args.max_keypoints] if args.max_keypoints else None,
        )
    else:
        if not args.image0 or not args.image1:
            parser.error("--image0 and --image1 are required for match mode")
        result = client.match(
            args.image0,
            args.image1,
            matcher=args.matcher,
            max_keypoints=args.max_keypoints,
            as_numpy=False,
        )

    dt = time.time() - t0
    if args.mode == "match":
        print(
            f"Matched in {dt:.3f}s | raw={result.get('num_raw_matches', 0)} "
            f"| ransac={result.get('num_ransac_matches', 0)}"
        )
    else:
        print(f"Completed '{args.mode}' in {dt:.3f}s")

    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
