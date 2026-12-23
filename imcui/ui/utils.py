"""Core matching, RANSAC verification, warping, and example helpers for IMCUI."""

import copy
from itertools import combinations
import os
from pathlib import Path
import pickle
import random
import re
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import cv2
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import poselib
import spaces
import torch
import yaml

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
from . import telemetry
from .examples import CLASSIC_ROTATIONS, CLASSIC_SCALES, download_classic_examples
from .modelcache import ModelCache
from .viz import (
    compose_pair_canvas,
    display_keypoints,
    display_matches,
)

warnings.simplefilter("ignore")

DEFAULT_SETTING_THRESHOLD = 0.1
DEFAULT_SETTING_MAX_FEATURES = 2000
DEFAULT_DEFAULT_KEYPOINT_THRESHOLD = 0.0
DEFAULT_ENABLE_RANSAC = True
DEFAULT_RANSAC_METHOD = "CV2_USAC_MAGSAC"
DEFAULT_RANSAC_REPROJ_THRESHOLD = 8
DEFAULT_RANSAC_CONFIDENCE = 0.9999
DEFAULT_RANSAC_MAX_ITER = 10000
DEFAULT_MIN_NUM_MATCHES = 4
DEFAULT_MATCHING_THRESHOLD = 0.2
DEFAULT_SETTING_GEOMETRY = "Homography"
GRADIO_VERSION = gr.__version__.split(".")[0]

model_cache = ModelCache()

ransac_zoo = {
    "POSELIB": "LO-RANSAC",
    "CV2_RANSAC": cv2.RANSAC,
    "CV2_USAC_MAGSAC": cv2.USAC_MAGSAC,
    "CV2_USAC_DEFAULT": cv2.USAC_DEFAULT,
    "CV2_USAC_FM_8PTS": cv2.USAC_FM_8PTS,
    "CV2_USAC_PROSAC": cv2.USAC_PROSAC,
    "CV2_USAC_FAST": cv2.USAC_FAST,
    "CV2_USAC_ACCURATE": cv2.USAC_ACCURATE,
    "CV2_USAC_PARALLEL": cv2.USAC_PARALLEL,
}


def load_config(config_name: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_name, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def validate_matcher_zoo(
    matcher_zoo: Dict[str, Dict[str, Union[str, bool]]],
) -> None:
    """Enforce the matcher display-name grammar documented in ``app.yaml``."""
    labels = [conf["info"]["name"] for conf in matcher_zoo.values()]
    assert all(labels), "Every matcher_zoo entry needs info.name"
    assert len(set(labels)) == len(labels), f"Duplicate matcher names: {labels}"
    for key, conf in matcher_zoo.items():
        label = conf["info"]["name"]
        assert label[0].isupper(), f"{key}: name must start uppercase: {label!r}"
        assert (
            label == label.strip() and "  " not in label
        ), f"{key}: extra whitespace in name: {label!r}"
        assert (
            "(" not in label or " (" in label
        ), f"{key}: put a space before '(': {label!r}"
        assert "(+" not in label and "+)" not in label, f"{key}: bad '+' in {label!r}"
        assert not re.search(
            r"(?<!\+)\+(?!\+)", label.replace(" + ", "")
        ), f"{key}: '+' needs one space on each side: {label!r}"
        if not conf["standalone"]:
            assert (
                " + " in label
            ), f"{key}: sparse pipeline name must read '<Feature> + <Matcher>': {label!r}"


def parse_match_config(conf: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve a raw ``matcher_zoo`` entry into deep-copied extractor/matcher dicts."""
    if conf["standalone"]:
        return {
            "matcher": copy.deepcopy(match_dense.confs.get(conf["matcher"])),
            "standalone": True,
            "info": copy.deepcopy(conf.get("info", {})),
        }
    return {
        "feature": copy.deepcopy(extract_features.confs.get(conf["feature"])),
        "matcher": copy.deepcopy(match_features.confs.get(conf["matcher"])),
        "standalone": False,
        "info": copy.deepcopy(conf.get("info", {})),
    }


def get_matcher_zoo(
    matcher_zoo: Dict[str, Dict[str, Union[str, bool]]],
) -> Dict[str, Dict[str, Union[Callable, bool]]]:
    """Validate and resolve all entries in ``matcher_zoo``."""
    validate_matcher_zoo(matcher_zoo)
    return {k: parse_match_config(v) for k, v in matcher_zoo.items()}


def get_model(match_conf: Dict[str, Any]):
    """Instantiate a matcher model on ``DEVICE``."""
    model_cls = dynamic_load(matchers, match_conf["model"]["name"])
    return model_cls(match_conf["model"]).eval().to(DEVICE)


def get_feature_model(conf: Dict[str, Dict[str, Any]]):
    """Instantiate a feature extractor model on ``DEVICE``."""
    model_cls = dynamic_load(extractors, conf["model"]["name"])
    return model_cls(conf["model"]).eval().to(DEVICE)


def gen_examples(data_root: Path) -> List[List[Any]]:
    """Build Classic Sacre Coeur example rows (normal, scaled, and rotated pairs)."""
    random.seed(1)
    example_algos = [
        "disk+lightglue",
        "xfeat(sparse)",
        "dedode",
        "loftr",
        "disk",
        "RoMa",
        "sift",
        "rord",
        "d2net",
        "aspanformer",
        "topicfm",
        "superpoint+superglue",
        "superpoint+lightglue",
        "superpoint+mnn",
        "disk",
    ]
    rotation_algos = [
        "sift",
        "rord",
        "sift+lightglue",
        "FlexGlue (SuperPoint)",
        "FlexGlue (ALIKED)",
    ]

    data_root = Path(data_root)
    mapping_dir = data_root / "sacre_coeur/mapping"
    if not mapping_dir.exists():
        download_classic_examples(data_root)

    images = sorted(
        p
        for p in mapping_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    def _sample(pool: List[Any], count: int = 5) -> List[Any]:
        return random.sample(pool, min(count, len(pool)))

    def _variant_pairs(
        subdir: str, tag: str, values: Tuple[Any, ...]
    ) -> List[List[Path]]:
        variant_dir = data_root / "sacre_coeur" / subdir
        pairs = [
            [img, variant_dir / f"{img.stem}_{tag}{val}.jpg"]
            for img in images
            for val in values
            if (variant_dir / f"{img.stem}_{tag}{val}.jpg").exists()
        ]
        return _sample(pairs)

    def _distribute(items: List[Any], choices: List[str]) -> List[str]:
        arr = np.array(choices, copy=True)
        np.random.shuffle(arr)
        arr = np.resize(arr, len(items))
        np.random.shuffle(arr)
        return arr.tolist()

    normal_pairs = _sample([list(p) for p in combinations(images, 2)])
    scale_pairs = _variant_pairs("mapping_scale", "scale", CLASSIC_SCALES)
    rot_pairs = _variant_pairs("mapping_rot", "rot", CLASSIC_ROTATIONS)

    all_pairs = rot_pairs + normal_pairs + scale_pairs
    all_matchers = _distribute(rot_pairs, rotation_algos) + _distribute(
        normal_pairs + scale_pairs, example_algos
    )

    return [
        [
            str(pair[0]),
            str(pair[1]),
            DEFAULT_SETTING_THRESHOLD,
            DEFAULT_SETTING_MAX_FEATURES,
            DEFAULT_DEFAULT_KEYPOINT_THRESHOLD,
            matcher_key,
            DEFAULT_RANSAC_METHOD,
            DEFAULT_RANSAC_REPROJ_THRESHOLD,
            DEFAULT_RANSAC_CONFIDENCE,
            DEFAULT_RANSAC_MAX_ITER,
        ]
        for pair, matcher_key in zip(all_pairs, all_matchers)
    ]


def _extract_matched_points(
    pred: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    if "mkeypoints0_orig" in pred and "mkeypoints1_orig" in pred:
        return pred["mkeypoints0_orig"], pred["mkeypoints1_orig"], "KEYPOINT"
    if "line_keypoints0_orig" in pred and "line_keypoints1_orig" in pred:
        return pred["line_keypoints0_orig"], pred["line_keypoints1_orig"], "LINE"
    return None, None, None


def set_null_pred(feature_type: Optional[str], pred: Dict[str, Any]) -> Dict[str, Any]:
    if feature_type == "KEYPOINT":
        pred["mmkeypoints0_orig"] = np.array([])
        pred["mmkeypoints1_orig"] = np.array([])
        pred["mmconf"] = np.array([])
    elif feature_type == "LINE":
        pred["mline_keypoints0_orig"] = np.array([])
        pred["mline_keypoints1_orig"] = np.array([])
    pred["H"] = None
    pred["geom_info"] = {}
    return pred


def _filter_matches_opencv(
    kp0: np.ndarray,
    kp1: np.ndarray,
    method: int = cv2.RANSAC,
    reproj_threshold: float = 3.0,
    confidence: float = 0.99,
    max_iter: int = 2000,
    geometry_type: str = "Homography",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    estimator = (
        cv2.findHomography if geometry_type == "Homography" else cv2.findFundamentalMat
    )
    try:
        mat, mask = estimator(
            kp0,
            kp1,
            method=method,
            ransacReprojThreshold=reproj_threshold,
            confidence=confidence,
            maxIters=max_iter,
        )
    except cv2.error:
        logger.error(f"OpenCV {geometry_type} estimation failed (n={len(kp0)})")
        return None, None
    if mat is None or mask is None:
        return None, None
    return mat, np.asarray(mask.ravel(), dtype=bool)


def _filter_matches_poselib(
    kp0: np.ndarray,
    kp1: np.ndarray,
    reproj_threshold: float = 3.0,
    confidence: float = 0.99,
    max_iter: int = 2000,
    geometry_type: str = "Homography",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    opts = {
        "max_iterations": max_iter,
        "success_prob": confidence,
        "max_reproj_error": reproj_threshold,
    }
    if geometry_type == "Homography":
        mat, info = poselib.estimate_homography(kp0, kp1, opts)
    elif geometry_type == "Fundamental":
        mat, info = poselib.estimate_fundamental(kp0, kp1, opts)
    else:
        raise NotImplementedError(f"Unknown geometry type: {geometry_type}")
    return mat, np.asarray(info["inliers"], dtype=bool)


def proc_ransac_matches(
    mkpts0: np.ndarray,
    mkpts1: np.ndarray,
    ransac_method: str = DEFAULT_RANSAC_METHOD,
    ransac_reproj_threshold: float = 3.0,
    ransac_confidence: float = 0.99,
    ransac_max_iter: int = 2000,
    geometry_type: str = "Homography",
):
    logger.info(f"ransac_method: {ransac_method}, geometry_type: {geometry_type}")
    if ransac_method.startswith("CV2"):
        return _filter_matches_opencv(
            mkpts0,
            mkpts1,
            ransac_zoo[ransac_method],
            ransac_reproj_threshold,
            ransac_confidence,
            ransac_max_iter,
            geometry_type,
        )
    if ransac_method.startswith("POSELIB"):
        return _filter_matches_poselib(
            mkpts0,
            mkpts1,
            ransac_reproj_threshold,
            ransac_confidence,
            ransac_max_iter,
            geometry_type,
        )
    raise NotImplementedError(f"Unsupported RANSAC method: {ransac_method}")


def compute_geometry(
    pred: Dict[str, Any],
    ransac_method: str = DEFAULT_RANSAC_METHOD,
    ransac_reproj_threshold: float = DEFAULT_RANSAC_REPROJ_THRESHOLD,
    ransac_confidence: float = DEFAULT_RANSAC_CONFIDENCE,
    ransac_max_iter: int = DEFAULT_RANSAC_MAX_ITER,
) -> Dict[str, Any]:
    """Estimate Fundamental, Homography, and stereo rectification matrices."""
    mkpts0, mkpts1, _ = _extract_matched_points(pred)
    if mkpts0 is None or mkpts1 is None or len(mkpts0) < 2 * DEFAULT_MIN_NUM_MATCHES:
        return {}

    geo_info: Dict[str, Any] = {}
    F, mask_f = proc_ransac_matches(
        mkpts0,
        mkpts1,
        ransac_method,
        ransac_reproj_threshold,
        ransac_confidence,
        ransac_max_iter,
        geometry_type="Fundamental",
    )
    if F is not None:
        geo_info["Fundamental"] = F.tolist()
        geo_info["mask_f"] = mask_f

    H, mask_h = proc_ransac_matches(
        mkpts0,
        mkpts1,
        ransac_method,
        ransac_reproj_threshold,
        ransac_confidence,
        ransac_max_iter,
        geometry_type="Homography",
    )
    if H is not None:
        geo_info["Homography"] = H.tolist()
        geo_info["mask_h"] = mask_h
        if F is not None:
            h0, w0 = pred["image0_orig"].shape[:2]
            try:
                _, H1, H2 = cv2.stereoRectifyUncalibrated(
                    mkpts0.reshape(-1, 2), mkpts1.reshape(-1, 2), F, imgSize=(w0, h0)
                )
                geo_info["H1"] = H1.tolist()
                geo_info["H2"] = H2.tolist()
            except cv2.error as exc:
                logger.error(f"StereoRectifyUncalibrated failed, skip: {exc}")
    return geo_info


def filter_matches(
    pred: Dict[str, Any],
    ransac_method: str = DEFAULT_RANSAC_METHOD,
    ransac_reproj_threshold: float = DEFAULT_RANSAC_REPROJ_THRESHOLD,
    ransac_confidence: float = DEFAULT_RANSAC_CONFIDENCE,
    ransac_max_iter: int = DEFAULT_RANSAC_MAX_ITER,
    ransac_estimator: Optional[str] = None,
) -> Dict[str, Any]:
    """Filter raw matches via RANSAC and populate inlier keypoints/lines and ``geom_info``."""
    mkpts0, mkpts1, feature_type = _extract_matched_points(pred)
    if mkpts0 is None or mkpts1 is None or len(mkpts0) < DEFAULT_MIN_NUM_MATCHES:
        return set_null_pred(feature_type, pred)

    if ransac_method not in ransac_zoo:
        ransac_method = DEFAULT_RANSAC_METHOD

    geom_info = compute_geometry(
        pred,
        ransac_method=ransac_method,
        ransac_reproj_threshold=ransac_reproj_threshold,
        ransac_confidence=ransac_confidence,
        ransac_max_iter=ransac_max_iter,
    )

    if "Homography" in geom_info:
        mask = geom_info["mask_h"]
        if feature_type == "KEYPOINT":
            pred["mmkeypoints0_orig"] = mkpts0[mask]
            pred["mmkeypoints1_orig"] = mkpts1[mask]
            pred["mmconf"] = pred["mconf"][mask]
        elif feature_type == "LINE":
            pred["mline_keypoints0_orig"] = mkpts0[mask]
            pred["mline_keypoints1_orig"] = mkpts1[mask]
        pred["H"] = np.array(geom_info["Homography"])
    else:
        set_null_pred(feature_type, pred)

    geom_info.pop("mask_h", None)
    geom_info.pop("mask_f", None)
    pred["geom_info"] = geom_info
    return pred


def wrap_images(
    img0: np.ndarray,
    img1: np.ndarray,
    geo_info: Optional[Dict[str, Any]],
    geom_type: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Warp ``img1`` into ``img0``'s coordinate frame using Homography or Fundamental."""
    if not geo_info or "Homography" not in geo_info:
        logger.warning(f"{geom_type} unavailable (too few matches)")
        return None, None

    try:
        if geom_type == "Homography":
            warp = np.linalg.inv(np.array(geo_info["Homography"]))
        elif geom_type == "Fundamental":
            if "H1" not in geo_info or "H2" not in geo_info:
                logger.warning("Stereo rectification matrices H1/H2 unavailable")
                return None, None
            warp = np.linalg.inv(np.array(geo_info["H1"])) @ np.array(geo_info["H2"])
        else:
            raise NotImplementedError(f"Unknown geometry type: {geom_type}")
    except np.linalg.LinAlgError:
        logger.warning(f"Singular {geom_type} matrix; skipping warp")
        return None, None

    h0, w0 = img0.shape[:2]
    rectified_img1 = cv2.warpPerspective(img1, warp, (w0, h0))
    pair_fig, _, _, _, _ = compose_pair_canvas(
        img0, rectified_img1, titles=["Image 0", "Image 1 - warped"]
    )
    return pair_fig, rectified_img1


def generate_warp_images(
    input_image0: Optional[np.ndarray],
    input_image1: Optional[np.ndarray],
    matches_info: Optional[Dict[str, Any]],
    choice: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute warped alignment image pair for the selected geometry type."""
    if (
        input_image0 is None
        or input_image1 is None
        or not matches_info
        or "geom_info" not in matches_info
        or choice == "No"
    ):
        return None, None
    return wrap_images(input_image0, input_image1, matches_info["geom_info"], choice)


def rewarp_from_state(
    state_cache: Optional[Dict[str, Any]],
    choice: str,
) -> Optional[np.ndarray]:
    """Re-render warped alignment when the user switches Homography / Fundamental."""
    if not state_cache or "image0_orig" not in state_cache:
        return None
    pair_img, warped = generate_warp_images(
        state_cache["image0_orig"], state_cache["image1_orig"], state_cache, choice
    )
    if warped is not None:
        state_cache["wrapped_image"] = warped
    return pair_img


def send_to_match(state_cache: Dict[str, Any]):
    """Send the original image 0 and warped image 1 back into the input slots."""
    if state_cache and state_cache.get("wrapped_image") is not None:
        return state_cache["image0_orig"], state_cache["wrapped_image"]
    return None, None


def _dump_state(state_cache: Dict[str, Any]) -> str:
    out_path = os.path.join(tempfile.gettempdir(), "imcui_output.pkl")
    with open(out_path, "wb") as fh:
        pickle.dump(state_cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def run_ransac(
    state_cache: Dict[str, Any],
    choice_geometry_type: str,
    ransac_method: str = DEFAULT_RANSAC_METHOD,
    ransac_reproj_threshold: float = DEFAULT_RANSAC_REPROJ_THRESHOLD,
    ransac_confidence: float = DEFAULT_RANSAC_CONFIDENCE,
    ransac_max_iter: int = DEFAULT_RANSAC_MAX_ITER,
):
    """Re-run RANSAC filtering and warping on the cached matching prediction."""
    if not state_cache:
        gr.Warning("Run Match first before rerunning RANSAC.")
        return None, {}, None, None

    t0 = time.time()
    filter_matches(
        state_cache,
        ransac_method=ransac_method,
        ransac_reproj_threshold=ransac_reproj_threshold,
        ransac_confidence=ransac_confidence,
        ransac_max_iter=ransac_max_iter,
    )
    output_matches_ransac, num_matches_ransac = display_matches(
        state_cache,
        titles=[
            "Image 0 - RANSAC matched keypoints",
            "Image 1 - RANSAC matched keypoints",
        ],
        tag="KPTS_RANSAC",
    )
    output_wrapped, warped_image = generate_warp_images(
        state_cache["image0_orig"],
        state_cache["image1_orig"],
        state_cache,
        choice_geometry_type,
    )
    plt.close("all")

    state_cache["num_matches_ransac"] = num_matches_ransac
    state_cache["wrapped_image"] = warped_image
    pkl_path = _dump_state(state_cache)
    logger.info(f"Rerun RANSAC completed in {time.time() - t0:.3f}s")

    return (
        output_matches_ransac,
        {
            "num_raw_matches": state_cache["num_matches_raw"],
            "num_ransac_matches": num_matches_ransac,
        },
        output_wrapped,
        pkl_path,
    )


def _apply_resize(
    pre: Dict[str, Any], force_resize: bool, width: int, height: int
) -> None:
    if not pre.get("force_resize", False):
        pre["force_resize"] = force_resize
    if force_resize:
        pre["width"] = width
        pre["height"] = height
        logger.info(f"Force resize to {width}x{height}")


def _progress_outputs(kpts, raw, ransac, match_conf, extract_conf, pred):
    return (
        kpts,
        raw,
        ransac,
        {},
        {"match_conf": match_conf, "extractor_conf": extract_conf},
        {"geom_info": pred.get("geom_info", {})},
        None,
        None,
        None,
    )


@spaces.GPU(duration=35)
def run_matching(
    image0: np.ndarray,
    image1: np.ndarray,
    match_threshold: float,
    extract_max_keypoints: int,
    keypoint_threshold: float,
    key: str,
    ransac_method: str = DEFAULT_RANSAC_METHOD,
    ransac_reproj_threshold: float = DEFAULT_RANSAC_REPROJ_THRESHOLD,
    ransac_confidence: float = DEFAULT_RANSAC_CONFIDENCE,
    ransac_max_iter: int = DEFAULT_RANSAC_MAX_ITER,
    choice_geometry_type: str = DEFAULT_SETTING_GEOMETRY,
    matcher_zoo: Optional[Dict[str, Any]] = None,
    force_resize: bool = False,
    image_width: int = 640,
    image_height: int = 480,
    max_distance_px: float = 3.0,
    min_covisibility: float = 0.0,
    use_cached_model: bool = True,
):
    """Run feature matching, RANSAC filtering, and visualization progressively."""
    if image0 is None or image1 is None:
        raise gr.Error("No images found! Please upload two images or pick an example.")

    t0 = time.time()
    model = copy.deepcopy(matcher_zoo[key])
    match_conf = model["matcher"]
    match_conf["model"]["match_threshold"] = match_threshold
    match_conf["model"]["max_keypoints"] = extract_max_keypoints
    if "keypoint_threshold" in match_conf["model"]:
        match_conf["model"]["keypoint_threshold"] = keypoint_threshold
    if "max_distance_px" in match_conf["model"]:
        match_conf["model"]["max_distance_px"] = max_distance_px
        match_conf["model"]["min_covisibility"] = min_covisibility

    if model["info"].get("efficiency", "high") == "low":
        gr.Warning(f"Matcher {model['info'].get('name', key)} is slow; please wait.")

    cache_key = f"{key}_{match_conf['model']['name']}"
    matcher = (
        model_cache.load_model(cache_key, get_model, match_conf)
        if use_cached_model
        else get_model(match_conf)
    )
    matcher.conf["max_keypoints"] = extract_max_keypoints
    matcher.conf["match_threshold"] = match_threshold
    if "max_distance_px" in matcher.conf:
        matcher.conf["max_distance_px"] = max_distance_px
        matcher.conf["min_covisibility"] = min_covisibility

    yield _progress_outputs(None, None, None, match_conf, {}, {})

    with torch.inference_mode():
        if model["standalone"]:
            _apply_resize(
                match_conf["preprocessing"], force_resize, image_width, image_height
            )
            pred = match_dense.match_images(
                matcher, image0, image1, match_conf["preprocessing"], device=DEVICE
            )
            extract_conf = None
        else:
            extract_conf = model["feature"]
            extract_conf["model"]["max_keypoints"] = extract_max_keypoints
            extract_conf["model"]["keypoint_threshold"] = keypoint_threshold
            ext_key = f"{key}_{extract_conf['model']['name']}"
            extractor = (
                model_cache.load_model(ext_key, get_feature_model, extract_conf)
                if use_cached_model
                else get_feature_model(extract_conf)
            )
            extractor.conf["max_keypoints"] = extract_max_keypoints
            extractor.conf["keypoint_threshold"] = keypoint_threshold
            _apply_resize(
                extract_conf["preprocessing"], force_resize, image_width, image_height
            )

            pred0 = extract_features.extract(
                extractor, image0, extract_conf["preprocessing"]
            )
            pred1 = extract_features.extract(
                extractor, image1, extract_conf["preprocessing"]
            )
            pred = match_features.match_images(matcher, pred0, pred1)

    telemetry.record(key, model["info"]["name"])

    skip = gr.skip()
    output_keypoints = display_keypoints(
        pred, titles=["Image 0 - Keypoints", "Image 1 - Keypoints"]
    )
    yield _progress_outputs(
        output_keypoints, skip, skip, match_conf, extract_conf, pred
    )

    output_matches_raw, num_matches_raw = display_matches(
        pred, titles=["Image 0 - Raw matches", "Image 1 - Raw matches"]
    )
    yield _progress_outputs(skip, output_matches_raw, skip, skip, skip, pred)

    filter_matches(
        pred,
        ransac_method=ransac_method,
        ransac_reproj_threshold=ransac_reproj_threshold,
        ransac_confidence=ransac_confidence,
        ransac_max_iter=ransac_max_iter,
    )
    output_matches_ransac, num_matches_ransac = display_matches(
        pred,
        titles=["Image 0 - RANSAC matches", "Image 1 - RANSAC matches"],
        tag="KPTS_RANSAC",
    )
    yield _progress_outputs(skip, skip, output_matches_ransac, skip, skip, pred)

    output_wrapped, warped_image = generate_warp_images(
        pred["image0_orig"], pred["image1_orig"], pred, choice_geometry_type
    )
    plt.close("all")

    pred["num_matches_raw"] = num_matches_raw
    pred["num_matches_ransac"] = num_matches_ransac
    pred["wrapped_image"] = warped_image
    pkl_path = _dump_state(pred)
    logger.info(f"TOTAL matching time: {time.time() - t0:.3f}s")

    yield (
        skip,
        skip,
        skip,
        {
            "num_raw_matches": num_matches_raw,
            "num_ransac_matches": num_matches_ransac,
        },
        {"match_conf": match_conf, "extractor_conf": extract_conf},
        {"geom_info": pred.get("geom_info", {})},
        output_wrapped,
        pred,
        pkl_path,
    )
