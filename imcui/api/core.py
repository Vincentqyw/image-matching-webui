"""High-level Python SDK for sparse and dense image matching and feature extraction."""

from contextlib import contextmanager
import copy
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union
import warnings

import cv2
import numpy as np
import torch

from ..hloc import (
    DEVICE,
    extract_features,
    extractors,
    logger,
    match_dense,
    match_features,
    matchers,
)
from ..hloc.utils.base_model import dynamic_load
from ..hloc.utils.geometry import scale_keypoints
from ..ui.utils import filter_matches, load_config, parse_match_config
from ..ui.viz import display_keypoints, display_matches

warnings.simplefilter("ignore")

DEFAULT_APP_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "app.yaml"
DEFAULT_MATCHER_KEY = "disk+lightglue"


class ImageMatchingAPI(torch.nn.Module):
    """Unified Python SDK for running any IMCUI sparse or dense matcher."""

    default_conf: Dict[str, Any] = {
        "ransac": {
            "enable": True,
            "method": "CV2_USAC_MAGSAC",
            "reproj_threshold": 3.0,
            "confidence": 0.9999,
            "max_iter": 10000,
        },
    }

    def __init__(
        self,
        conf: Optional[Union[Dict[str, Any], str]] = None,
        device: Optional[Union[str, torch.device]] = None,
        detect_threshold: Optional[float] = None,
        max_keypoints: Optional[int] = None,
        match_threshold: Optional[float] = None,
    ) -> None:
        """Initialize a matcher from a ``matcher_zoo`` key or config dict.

        Args:
            conf: Matcher key from ``app.yaml`` (e.g. ``"disk+lightglue"``),
                a raw/resolved matcher config dict, or ``None`` (defaults to ``"disk+lightglue"``).
            device: Torch device string or object (defaults to ``imcui.hloc.DEVICE``).
            detect_threshold: Optional keypoint detection score threshold override.
            max_keypoints: Optional maximum keypoints override.
            match_threshold: Optional match confidence threshold override.
        """
        super().__init__()
        self.device = str(device if device is not None else DEVICE)
        resolved = self._resolve_conf(conf)
        ransac_conf = {**self.default_conf["ransac"], **resolved.get("ransac", {})}
        self.conf: Dict[str, Any] = {**resolved, "ransac": ransac_conf}
        self.standalone = bool(self.conf.get("standalone", "feature" not in self.conf))
        self.extract_conf: Optional[Dict[str, Any]] = None
        self.match_conf: Dict[str, Any] = {}
        self.extractor = None
        self.matcher = None
        self.pred: Optional[Dict[str, Any]] = None

        self._apply_defaults(detect_threshold, max_keypoints, match_threshold)
        self._init_models()

        if self.device.startswith("cuda") and torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated(self.device) / 1024**2
            resv_mb = torch.cuda.memory_reserved(self.device) / 1024**2
            logger.info(
                f"GPU memory allocated: {alloc_mb:.1f} MB (reserved: {resv_mb:.1f} MB)"
            )

    @staticmethod
    def available_matchers(
        config_path: Optional[Union[str, Path]] = None,
        enabled_only: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Return matcher entries from ``app.yaml``."""
        cfg = load_config(str(config_path or DEFAULT_APP_CONFIG_PATH))
        zoo = cfg.get("matcher_zoo", {})
        return {
            k: copy.deepcopy(v)
            for k, v in zoo.items()
            if not enabled_only or v.get("enable", True)
        }

    @classmethod
    def resolve_matcher_config(
        cls,
        matcher_key: str,
        config_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Resolve a ``matcher_zoo`` key from ``app.yaml`` into model configs."""
        zoo = cls.available_matchers(config_path=config_path, enabled_only=False)
        if matcher_key not in zoo:
            names = ", ".join(
                sorted(k for k, v in zoo.items() if v.get("enable", True))
            )
            raise ValueError(f"Unknown matcher '{matcher_key}'. Available: {names}")
        entry = zoo[matcher_key]
        if not entry.get("enable", True):
            raise ValueError(f"Matcher '{matcher_key}' is disabled in configuration.")
        return copy.deepcopy(parse_match_config(copy.deepcopy(entry)))

    @classmethod
    def from_matcher(
        cls,
        matcher_key: str,
        config_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any,
    ) -> "ImageMatchingAPI":
        """Construct an ``ImageMatchingAPI`` directly from a ``matcher_zoo`` key."""
        resolved = cls.resolve_matcher_config(matcher_key, config_path=config_path)
        return cls(conf=resolved, device=device, **kwargs)

    def _resolve_conf(
        self, conf: Optional[Union[Dict[str, Any], str]]
    ) -> Dict[str, Any]:
        if conf is None:
            return self.resolve_matcher_config(DEFAULT_MATCHER_KEY)
        if isinstance(conf, str):
            return self.resolve_matcher_config(conf)
        if not isinstance(conf, dict) or not conf:
            raise ValueError("`conf` must be a non-empty config dict or matcher key.")
        copied = copy.deepcopy(conf)
        if "matcher" not in copied:
            raise ValueError("Configuration dictionary must contain a 'matcher' key.")
        if isinstance(copied["matcher"], str):
            return copy.deepcopy(parse_match_config(copied))

        standalone = bool(copied.get("standalone", "feature" not in copied))
        copied["standalone"] = standalone
        if standalone:
            base = match_dense.confs.get(copied["matcher"]["model"]["name"])
            if base and "preprocessing" not in copied["matcher"]:
                copied["matcher"] = {**copy.deepcopy(base), **copied["matcher"]}
            return copied

        if "feature" not in copied:
            raise ValueError("Non-standalone config must include a 'feature' key.")
        if isinstance(copied["feature"], str):
            copied["feature"] = copy.deepcopy(extract_features.confs[copied["feature"]])
        return copied

    def _apply_defaults(
        self,
        detect_threshold: Optional[float],
        max_keypoints: Optional[int],
        match_threshold: Optional[float],
    ) -> None:
        matcher_model = self.conf["matcher"].setdefault("model", {})
        if match_threshold is not None:
            matcher_model["match_threshold"] = match_threshold
        elif self.standalone and "match_threshold" not in matcher_model:
            matcher_model["match_threshold"] = 0.2

        if self.standalone:
            if max_keypoints is not None:
                matcher_model["max_keypoints"] = max_keypoints
            self.extract_conf = None
        else:
            feat_model = self.conf["feature"].setdefault("model", {})
            feat_model["max_keypoints"] = (
                max_keypoints
                if max_keypoints is not None
                else feat_model.get("max_keypoints", 1024)
            )
            feat_model["keypoint_threshold"] = (
                detect_threshold
                if detect_threshold is not None
                else feat_model.get("keypoint_threshold", 0.015)
            )
            self.extract_conf = self.conf["feature"]

        self.match_conf = self.conf["matcher"]

    def _init_models(self) -> None:
        matcher_cls = dynamic_load(matchers, self.match_conf["model"]["name"])
        self.matcher = matcher_cls(self.match_conf["model"]).eval().to(self.device)
        if not self.standalone and self.extract_conf is not None:
            extractor_cls = dynamic_load(extractors, self.extract_conf["model"]["name"])
            self.extractor = (
                extractor_cls(self.extract_conf["model"]).eval().to(self.device)
            )

    @contextmanager
    def _override_conf(
        self,
        *,
        match_threshold: Optional[float] = None,
        max_keypoints: Optional[int] = None,
        keypoint_threshold: Optional[float] = None,
    ) -> Iterator[None]:
        """Temporarily apply per-call model config overrides and restore afterward."""
        saved = []

        def _set(conf: Any, key: str, value: Any) -> None:
            saved.append((conf, key, key in conf, conf.get(key)))
            conf[key] = value

        try:
            if self.matcher is not None:
                if match_threshold is not None:
                    _set(self.matcher.conf, "match_threshold", match_threshold)
                if max_keypoints is not None:
                    _set(self.matcher.conf, "max_keypoints", max_keypoints)
            if self.extractor is not None:
                if max_keypoints is not None:
                    _set(self.extractor.conf, "max_keypoints", max_keypoints)
                if keypoint_threshold is not None:
                    _set(self.extractor.conf, "keypoint_threshold", keypoint_threshold)
            yield
        finally:
            for conf, key, existed, old_val in reversed(saved):
                if existed:
                    conf[key] = old_val
                else:
                    conf.pop(key, None)

    @staticmethod
    def _prepare_image(image: np.ndarray) -> np.ndarray:
        """Normalize a 2D/3D NumPy image (uint8 or float [0, 1], RGB/RGBA/gray) to uint8."""
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Expected numpy.ndarray image, got {type(image).__name__}."
            )
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

        arr = image
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if (arr.size and float(np.nanmax(arr)) <= 1.0) else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] != 3:
                raise ValueError(f"Unsupported channel count {arr.shape[2]} in image.")

        return np.ascontiguousarray(arr)

    @staticmethod
    def _to_numpy(pred: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pred.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().cpu()[0].numpy()
            elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
                out[k] = v[0].detach().cpu().numpy()
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def extract(
        self,
        img0: np.ndarray,
        max_keypoints: Optional[int] = None,
        keypoint_threshold: Optional[float] = None,
        binarize: bool = False,
    ) -> Dict[str, Any]:
        """Extract local keypoints and descriptors from a single image (sparse matchers)."""
        if self.extractor is None or self.extract_conf is None:
            raise ValueError(
                "Feature extraction requires a sparse (non-standalone) matcher."
            )

        img = self._prepare_image(img0)
        with self._override_conf(
            max_keypoints=max_keypoints,
            keypoint_threshold=keypoint_threshold,
        ):
            pred = extract_features.extract(
                self.extractor,
                img,
                self.extract_conf.get("preprocessing", {}),
                device=self.device,
            )

        pred = self._to_numpy(pred)
        scale = pred["original_size"] / pred["size"]
        pred["keypoints_orig"] = (
            scale_keypoints(torch.from_numpy(pred["keypoints"] + 0.5), scale) - 0.5
        ).numpy()

        if binarize:
            pred["descriptors"] = (pred["descriptors"] > 0).astype(np.uint8).T
        return pred

    @torch.inference_mode()
    def forward(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        *,
        ransac: Optional[bool] = None,
        ransac_method: Optional[str] = None,
        ransac_reproj_threshold: Optional[float] = None,
        match_threshold: Optional[float] = None,
        max_keypoints: Optional[int] = None,
        keypoint_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Match an image pair and optionally run RANSAC geometric verification."""
        arr0, arr1 = self._prepare_image(img0), self._prepare_image(img1)
        with self._override_conf(
            match_threshold=match_threshold,
            max_keypoints=max_keypoints,
            keypoint_threshold=keypoint_threshold,
        ):
            if self.standalone:
                pred = match_dense.match_images(
                    self.matcher,
                    arr0,
                    arr1,
                    self.match_conf.get("preprocessing", {}),
                    device=self.device,
                )
            else:
                pre = (
                    self.extract_conf.get("preprocessing", {})
                    if self.extract_conf
                    else {}
                )
                pred0 = extract_features.extract(
                    self.extractor, arr0, pre, device=self.device
                )
                pred1 = extract_features.extract(
                    self.extractor, arr1, pre, device=self.device
                )
                pred = match_features.match_images(self.matcher, pred0, pred1)

        rc = self.conf["ransac"]
        if rc["enable"] if ransac is None else ransac:
            method = ransac_method or rc.get("method", "CV2_USAC_MAGSAC")
            method = "CV2_RANSAC" if method == "RANSAC" else method
            pred = filter_matches(
                pred,
                ransac_method=method,
                ransac_reproj_threshold=ransac_reproj_threshold
                or rc.get("reproj_threshold", 3.0),
                ransac_confidence=rc.get("confidence", 0.9999),
                ransac_max_iter=rc.get("max_iter", 10000),
            )

        self.pred = pred
        return pred

    def match(
        self, img0: np.ndarray, img1: np.ndarray, **kwargs: Any
    ) -> Dict[str, Any]:
        """Alias for :meth:`forward`."""
        return self.forward(img0, img1, **kwargs)

    def visualize(
        self, log_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, np.ndarray]:
        """Render keypoints, raw matches, and RANSAC inliers as RGB arrays (and optional PNGs)."""
        if self.pred is None:
            raise RuntimeError(
                "No predictions available. Call forward(img0, img1) first."
            )

        pred = self.pred
        figs = {
            "keypoints": display_keypoints(
                pred, titles=["Image 0 - Keypoints", "Image 1 - Keypoints"]
            ),
            "matches_raw": display_matches(
                pred,
                titles=[
                    "Image 0 - Raw matched keypoints",
                    "Image 1 - Raw matched keypoints",
                ],
                tag="KPTS_RAW",
            )[0],
            "matches_ransac": display_matches(
                pred,
                titles=[
                    "Image 0 - Ransac matched keypoints",
                    "Image 1 - Ransac matched keypoints",
                ],
                tag="KPTS_RANSAC",
            )[0],
        }

        if log_path is not None:
            out_dir = Path(log_path)
            out_dir.mkdir(parents=True, exist_ok=True)
            m_name = self.conf["matcher"]["model"]["name"]
            postfix = (
                str(m_name)
                if self.standalone
                else f"{self.conf['feature']['model']['name']}_{m_name}"
            )
            for name, img in figs.items():
                cv2.imwrite(
                    str(out_dir / f"img_{name}_{postfix}.png"), img[:, :, ::-1].copy()
                )

        return figs
