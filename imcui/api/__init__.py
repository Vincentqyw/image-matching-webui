"""Schemas and image-decoding helpers for ``imcui.api``."""

import base64
import binascii
import io
from typing import List, Optional

import numpy as np
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from ..hloc import logger
from .core import ImageMatchingAPI


class ImagesInput(BaseModel):
    """Request payload for ``POST /v1/extract`` (ignores legacy metadata fields)."""

    model_config = ConfigDict(extra="ignore")

    data: List[str] = Field(
        default_factory=list,
        description="Base64-encoded images (raw base64 or data URLs).",
    )
    max_keypoints: List[int] = Field(
        default_factory=list,
        description="Optional per-image maximum keypoint count.",
    )
    matcher: Optional[str] = Field(
        default=None,
        description="Optional sparse matcher key from app.yaml (e.g., 'disk+lightglue').",
    )
    keypoint_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional keypoint detection score threshold override.",
    )
    binarize: bool = Field(
        default=False,
        description="Binarize descriptors to uint8 (0/1) and transpose to N x D.",
    )
    include_images: bool = Field(
        default=False,
        description="Include raw and preprocessed image arrays in the JSON response.",
    )


class MatchRequest(BaseModel):
    """Request payload for ``POST /v1/match/base64``."""

    image0: str = Field(..., description="First image encoded as base64 or data URL.")
    image1: str = Field(..., description="Second image encoded as base64 or data URL.")
    matcher: Optional[str] = Field(
        default=None,
        description="Matcher key from matcher_zoo (defaults to server config).",
    )
    ransac: bool = Field(default=True, description="Enable RANSAC verification.")
    ransac_method: str = Field(
        default="CV2_USAC_MAGSAC",
        description="RANSAC estimator (e.g., 'CV2_USAC_MAGSAC', 'POSELIB').",
    )
    ransac_reproj_threshold: float = Field(
        default=8.0,
        gt=0.0,
        description="RANSAC reprojection error threshold in pixels.",
    )
    match_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_keypoints: Optional[int] = Field(default=None, gt=0)
    keypoint_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    include_images: bool = Field(
        default=False,
        description="Include original/preprocessed image arrays in the response.",
    )


# Backward-compatible alias
MatchBase64Request = MatchRequest


def decode_base64_to_image(encoding: str) -> Image.Image:
    """Decode a raw base64 string or ``data:image/...;base64,...`` URI to a PIL Image."""
    payload = encoding.strip() if isinstance(encoding, str) else ""
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image encoding")
    if payload.startswith("data:image/") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=True)
        image = Image.open(io.BytesIO(raw))
        image.load()
        return image
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning(f"API cannot decode image: {exc}")
        raise HTTPException(status_code=400, detail="Invalid encoded image") from exc


def to_base64_nparray(encoding: str) -> np.ndarray:
    """Decode a base64 image string to an RGB ``uint8`` NumPy array."""
    image = decode_base64_to_image(encoding)
    return np.array(image.convert("RGB"), dtype=np.uint8)


__all__ = [
    "ImageMatchingAPI",
    "ImagesInput",
    "MatchBase64Request",
    "MatchRequest",
    "decode_base64_to_image",
    "to_base64_nparray",
]
