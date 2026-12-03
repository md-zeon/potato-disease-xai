"""Lightweight HSV-based leaf segmentation.

Used for two things:
1. The optional segmentation step before classification (raw vs. segmented ablation).
2. An out-of-distribution guard: if too little of the image looks like leaf,
   the object probably is not a potato leaf at all.

This is deliberately classical computer vision (no training) so it is fast,
explainable, and runs anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import MIN_LEAF_COVERAGE


@dataclass
class LeafSegmentation:
    mask: np.ndarray
    coverage: float
    bbox: tuple[int, int, int, int] | None
    cropped_rgb: np.ndarray | None
    masked_rgb: np.ndarray | None
    is_leaf: bool


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def segment_leaf(
    rgb: np.ndarray,
    min_coverage: float = MIN_LEAF_COVERAGE,
    padding: float = 0.04,
) -> LeafSegmentation:
    """Segment the leaf from the background using HSV colour thresholds."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Healthy green tissue.
    green = cv2.inRange(hsv, (25, 35, 35), (95, 255, 255))
    # Yellow / brown diseased tissue commonly seen on blight lesions.
    yellow_brown = cv2.inRange(hsv, (8, 35, 35), (32, 255, 255))
    raw_mask = cv2.bitwise_or(green, yellow_brown)

    total_pixels = float(raw_mask.shape[0] * raw_mask.shape[1])

    # Coverage is measured from the largest *coherent* region of the raw mask,
    # before morphological closing. Closing can merge scattered noise pixels into
    # a fake blob, so it is only used for the clean display mask below.
    raw_contour = _largest_contour(raw_mask)
    raw_area = float(cv2.contourArea(raw_contour)) if raw_contour is not None else 0.0
    coverage = raw_area / total_pixels if total_pixels else 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contour = _largest_contour(mask)
    if contour is None:
        return LeafSegmentation(
            mask=mask,
            coverage=coverage,
            bbox=None,
            cropped_rgb=None,
            masked_rgb=None,
            is_leaf=coverage >= min_coverage,
        )

    # Keep only the largest leaf region so stray green background does not leak in.
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [contour], -1, 255, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(contour)
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(rgb.shape[1], x + w + pad_x)
    y1 = min(rgb.shape[0], y + h + pad_y)

    cropped = rgb[y0:y1, x0:x1].copy() if (x1 > x0 and y1 > y0) else None

    masked = rgb.copy()
    masked[clean_mask == 0] = 0  # black background

    return LeafSegmentation(
        mask=clean_mask,
        coverage=coverage,
        bbox=(int(x0), int(y0), int(x1), int(y1)),
        cropped_rgb=cropped,
        masked_rgb=masked,
        is_leaf=coverage >= min_coverage,
    )


def segmentation_overlay(rgb: np.ndarray, seg: LeafSegmentation) -> np.ndarray:
    """Return the original image with the detected leaf outline drawn on it."""
    out = rgb.copy()
    contours, _ = cv2.findContours(seg.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (46, 125, 50), thickness=3)
    return out
