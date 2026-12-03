"""Image loading and model-input preparation."""
from __future__ import annotations

import io
import os
from typing import Union

import numpy as np
from PIL import Image

from .config import IMG_SIZE


def to_rgb_array(image: Union[np.ndarray, Image.Image, str, bytes, io.BytesIO]) -> np.ndarray:
    """Convert a variety of image inputs to an RGB uint8 numpy array."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim != 3:
            raise ValueError(f"Expected a 2D or 3D image array, got shape {arr.shape}")
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.shape[-1] != 3:
            raise ValueError(f"Expected 3 colour channels, got {arr.shape[-1]}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(image, bytes):
        image = io.BytesIO(image)

    if isinstance(image, (str, os.PathLike, io.BytesIO)):
        with Image.open(image) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    raise TypeError(f"Unsupported image type: {type(image)!r}")


def prepare_input(rgb: np.ndarray, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Resize an RGB image and wrap it in a batch of raw [0, 255] floats.

    EfficientNetB0 is built with ``include_preprocessing=True`` in Keras, so it
    performs its own rescaling/normalisation internally. Feeding raw RGB values
    here keeps training and inference exactly consistent.
    """
    img = Image.fromarray(rgb).resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def denormalise_for_display(array: np.ndarray) -> np.ndarray:
    """Clamp an image array to uint8 for display."""
    return np.clip(array, 0, 255).astype(np.uint8)
