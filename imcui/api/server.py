"""REST API server for Image Matching WebUI (FastAPI + optional Ray Serve)."""

import argparse
from collections import OrderedDict
from contextlib import asynccontextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Set, Union
import warnings

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger
import numpy as np
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import torch

from ..hloc import DEVICE
from ..hloc.utils.io import read_yaml
from ..ui import get_version
from . import ImagesInput, MatchRequest, to_base64_nparray
from .core import DEFAULT_APP_CONFIG_PATH, DEFAULT_MATCHER_KEY, ImageMatchingAPI

warnings.simplefilter("ignore")

DEFAULT_API_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "api.yaml"
SKIP_IMAGE_KEYS: Set[str] = {"image", "image0", "image1", "image0_orig", "image1_orig"}


def _package_version() -> Optional[str]:
    try:
        return importlib_metadata.version("imcui")
    except importlib_metadata.PackageNotFoundError:
        return None


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return (
        value
        if isinstance(value, (str, int, float, bool)) or value is None
        else str(value)
    )


def serialize_prediction(
    output: Dict[str, Any],
    skip_keys: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Convert a prediction dict with NumPy arrays into a JSON-serializable dict."""
    excluded = SKIP_IMAGE_KEYS if skip_keys is None else skip_keys
    return {
        k: _to_jsonable(v)
        for k, v in output.items()
        if k not in excluded and v is not None
    }


def load_upload_image(file_obj: Union[str, Path, UploadFile]) -> np.ndarray:
    """Read a FastAPI ``UploadFile`` or local path into an RGB ``uint8`` array."""
    try:
        src = Path(file_obj) if isinstance(file_obj, (str, Path)) else file_obj.file
        if hasattr(src, "seek"):
            src.seek(0)
        with Image.open(src) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image file: {exc}"
        ) from exc


class MatcherPool:
    """Thread-safe LRU cache of ``ImageMatchingAPI`` instances."""

    def __init__(
        self,
        default_conf: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
        app_config_path: Optional[Path] = None,
        max_cached_models: int = 4,
    ) -> None:
        self.default_conf = default_conf
        self.device = str(device or DEVICE)
        self.app_config_path = Path(app_config_path or DEFAULT_APP_CONFIG_PATH)
        self.max_cached_models = max(1, int(max_cached_models))
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, ImageMatchingAPI] = OrderedDict()
        self._zoo = ImageMatchingAPI.available_matchers(
            self.app_config_path, enabled_only=True
        )
        self.default_key = self._infer_default_key()

    def _infer_default_key(self) -> str:
        if not self.default_conf or not isinstance(
            self.default_conf.get("matcher"), dict
        ):
            return DEFAULT_MATCHER_KEY
        m_name = self.default_conf["matcher"].get("model", {}).get("name", "default")
        if (
            not self.default_conf.get("standalone", True)
            and "feature" in self.default_conf
        ):
            f_name = (
                self.default_conf["feature"].get("model", {}).get("name", "feature")
            )
            return f"{f_name}+{m_name}"
        return m_name

    def loaded_matchers(self) -> List[str]:
        with self._lock:
            return list(self._cache.keys())

    def list_matchers(self) -> Dict[str, Any]:
        items = [
            {
                "key": key,
                "name": entry.get("info", {}).get("name", key),
                "standalone": bool(entry.get("standalone", True)),
                **{
                    field: entry.get("info", {}).get(field)
                    for field in ("source", "efficiency", "paper", "github", "project")
                },
            }
            for key, entry in sorted(
                self._zoo.items(), key=lambda kv: kv[1]["info"]["name"].lower()
            )
        ]
        return {
            "count": len(items),
            "default_matcher": self.default_key,
            "matchers": items,
        }

    def get(self, matcher: Optional[str] = None) -> ImageMatchingAPI:
        cache_key = matcher or "__default__"
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            if matcher is None:
                api = ImageMatchingAPI(conf=self.default_conf, device=self.device)
            else:
                try:
                    api = ImageMatchingAPI.from_matcher(
                        matcher, config_path=self.app_config_path, device=self.device
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            self._cache[cache_key] = api
            while len(self._cache) > self.max_cached_models:
                evicted, _ = self._cache.popitem(last=False)
                logger.info(f"Evicted cached API matcher: {evicted}")
            return api

    def match(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        *,
        matcher: Optional[str] = None,
        include_images: bool = False,
        **match_kwargs: Any,
    ) -> Dict[str, Any]:
        with self._lock:
            pred = self.get(matcher).match(img0, img1, **match_kwargs)
        result = serialize_prediction(
            pred, skip_keys=set() if include_images else SKIP_IMAGE_KEYS
        )
        result["matcher"] = matcher or self.default_key
        result["num_raw_matches"] = len(result.get("mkeypoints0_orig", []))
        result["num_ransac_matches"] = len(result.get("mmkeypoints0_orig", []))
        return result

    def extract(self, req: ImagesInput) -> List[Dict[str, Any]]:
        if not req.data:
            raise HTTPException(
                status_code=400, detail="`data` must contain at least one image."
            )
        with self._lock:
            api = self.get(req.matcher)
            if api.standalone or api.extractor is None:
                raise HTTPException(
                    status_code=400,
                    detail="Feature extraction is only supported for sparse matchers.",
                )
            skip = set() if req.include_images else {"image", "image_orig"}
            return [
                serialize_prediction(
                    api.extract(
                        to_base64_nparray(enc),
                        max_keypoints=req.max_keypoints[i]
                        if i < len(req.max_keypoints)
                        else None,
                        keypoint_threshold=req.keypoint_threshold,
                        binarize=req.binarize,
                    ),
                    skip_keys=skip,
                )
                for i, enc in enumerate(req.data)
            ]


def _load_api_yaml(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(config_path or DEFAULT_API_CONFIG_PATH)
    return read_yaml(path) if path.exists() else {}


def create_app(
    conf: Optional[Dict[str, Any]] = None,
    config_path: Optional[Path] = None,
    device: Optional[str] = None,
    app_config_path: Optional[Path] = None,
    lazy_load: bool = False,
) -> FastAPI:
    """Create the FastAPI application for IMCUI image matching."""
    yaml_cfg = _load_api_yaml(config_path) if conf is None else {}
    pool = MatcherPool(
        default_conf=conf if conf is not None else yaml_cfg.get("api"),
        device=device or str(DEVICE),
        app_config_path=app_config_path,
        max_cached_models=yaml_cfg.get("service", {}).get("max_cached_models", 4),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not lazy_load:
            pool.get(None)
        yield

    fastapi_app = FastAPI(
        title="Image Matching WebUI API",
        description="REST API for sparse/dense image matching, RANSAC verification, and feature extraction.",
        version=get_version(),
        lifespan=lifespan,
    )
    fastapi_app.state.pool = pool

    @fastapi_app.get("/", summary="Service overview")
    def root() -> Dict[str, str]:
        return {
            "service": "Image Matching WebUI API",
            "version": get_version(),
            "docs": "/docs",
            "health": "/health",
            "matchers": "/v1/matchers",
        }

    @fastapi_app.get("/health", summary="Health check")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": get_version(),
            "device": pool.device,
            "default_matcher": pool.default_key,
            "loaded_matchers": pool.loaded_matchers(),
        }

    @fastapi_app.get("/version", summary="API version")
    async def version() -> Dict[str, Optional[str]]:
        return {"version": get_version(), "package_version": _package_version()}

    @fastapi_app.get("/v1/matchers", summary="List available matchers")
    async def list_matchers() -> Dict[str, Any]:
        return pool.list_matchers()

    @fastapi_app.post("/v1/match", summary="Match two uploaded image files")
    async def match_files(
        image0: UploadFile = File(...),
        image1: UploadFile = File(...),
        matcher: Optional[str] = Query(default=None),
        ransac: bool = Query(default=True),
        ransac_method: str = Query(default="CV2_USAC_MAGSAC"),
        ransac_reproj_threshold: float = Query(default=8.0, gt=0.0),
        match_threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
        max_keypoints: Optional[int] = Query(default=None, gt=0),
        keypoint_threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
        include_images: bool = Query(default=False),
    ) -> JSONResponse:
        result = await run_in_threadpool(
            pool.match,
            load_upload_image(image0),
            load_upload_image(image1),
            matcher=matcher,
            ransac=ransac,
            ransac_method=ransac_method,
            ransac_reproj_threshold=ransac_reproj_threshold,
            match_threshold=match_threshold,
            max_keypoints=max_keypoints,
            keypoint_threshold=keypoint_threshold,
            include_images=include_images,
        )
        return JSONResponse(content=result)

    @fastapi_app.post("/v1/match/base64", summary="Match two base64-encoded images")
    async def match_base64(req: MatchRequest) -> JSONResponse:
        opts = req.model_dump(exclude={"image0", "image1"})
        result = await run_in_threadpool(
            pool.match,
            to_base64_nparray(req.image0),
            to_base64_nparray(req.image1),
            **opts,
        )
        return JSONResponse(content=result)

    @fastapi_app.post("/v1/extract", summary="Extract keypoints and descriptors")
    async def extract(req: ImagesInput) -> JSONResponse:
        return JSONResponse(content=await run_in_threadpool(pool.extract, req))

    return fastapi_app


# ASGI entry point for `uvicorn imcui.api.server:app`
app = create_app(lazy_load=True)


def run_ray_server(config: Dict[str, Any], device: str = str(DEVICE)) -> None:
    """Launch a multi-replica Ray Serve deployment using ``api.yaml`` settings."""
    import ray
    from ray import serve

    if ray.is_initialized():
        ray.shutdown()

    svc = config.get("service", {})
    actor_opts = {
        **svc.get("ray_actor_options", {}),
        "num_gpus": 1 if torch.cuda.is_available() else 0,
    }
    ray.init(dashboard_port=svc.get("dashboard_port", 8265), ignore_reinit_error=True)
    serve.start(http_options=svc.get("http_options", {"host": "0.0.0.0", "port": 8001}))

    api_conf = config.get("api")

    @serve.deployment(
        num_replicas=svc.get("num_replicas", 1), ray_actor_options=actor_opts
    )
    @serve.ingress(lambda: create_app(conf=api_conf, device=device))
    class ImageMatchingService:
        pass

    serve.run(
        ImageMatchingService.bind(),
        route_prefix=svc.get("route_prefix", "/"),
        blocking=True,
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Image Matching WebUI API Server")
    parser.add_argument("--config", type=Path, default=DEFAULT_API_CONFIG_PATH)
    parser.add_argument("--backend", choices=["fastapi", "ray"], default="fastapi")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--device", type=str, default=str(DEVICE))
    args = parser.parse_args(argv)

    logger.info(f"Using API config file: {args.config}")
    config = _load_api_yaml(args.config)
    if args.backend == "ray":
        run_ray_server(config, device=args.device)
        return

    import uvicorn

    http_opts = config.get("service", {}).get("http_options", {})
    uvicorn.run(
        create_app(conf=config.get("api"), device=args.device),
        host=args.host or http_opts.get("host", "0.0.0.0"),
        port=int(args.port or http_opts.get("port", 8001)),
    )


if __name__ == "__main__":
    main()
