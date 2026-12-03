"""Regression test for Grad-CAM on a nested EfficientNetB0 model.

Run with:
    python tests/test_gradcam.py

Requires models/efficientnetb0.keras. This is a plain assert-based script so it
needs no extra test dependency.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DATA_DIR  # noqa: E402
from src.gradcam import compute_heatmap, find_last_conv_layer, overlay_heatmap  # noqa: E402
from src.inference import PotatoDiseasePredictor  # noqa: E402
from src.preprocess import prepare_input, to_rgb_array  # noqa: E402


def main() -> None:
    predictor = PotatoDiseasePredictor()
    print("last conv layer:", find_last_conv_layer(predictor.model))

    folder = DATA_DIR / CLASS_NAMES[0]
    path = next(p for p in sorted(folder.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    batch = prepare_input(to_rgb_array(path))

    for method in ("gradcam", "gradcam++"):
        heatmap, idx = compute_heatmap(predictor.model, batch, method=method)
        print(f"{method}: shape={heatmap.shape} idx={idx} min={heatmap.min():.4f} max={heatmap.max():.4f}")
        assert heatmap.ndim == 2, f"{method}: expected a 2D heatmap"
        assert np.isfinite(heatmap).all(), f"{method}: heatmap contains NaN/Inf"
        assert heatmap.max() > 0, f"{method}: heatmap is empty"
        assert 0 <= idx < len(CLASS_NAMES), f"{method}: bad class index"

        overlay, colored = overlay_heatmap(to_rgb_array(path), heatmap)
        assert overlay.shape[-1] == 3 and colored.shape[-1] == 3

    print("PASS: Grad-CAM and Grad-CAM++ both work on the trained model")


if __name__ == "__main__":
    main()
