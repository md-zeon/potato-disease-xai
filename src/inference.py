"""Single-image inference pipeline used by the Streamlit app."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DISPLAY_NAMES,
    IMG_SIZE,
    MIN_LEAF_COVERAGE,
    OOD_ENTROPY_THRESHOLD,
)
from .gradcam import compute_heatmap, overlay_heatmap
from .preprocess import prepare_input, to_rgb_array
from .segmentation import segment_leaf, segmentation_overlay
from .uncertainty import normalised_entropy, uncertainty_level


class PotatoDiseasePredictor:
    """Loads a trained Keras model once and explains its predictions."""

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Train it on Colab (notebooks/train_efficientnet.ipynb) and place the "
                ".keras file in the models/ folder."
            )

        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        self.class_names = list(CLASS_NAMES)

    # ------------------------------------------------------------------ #
    def _probabilities(self, batch: np.ndarray, tta: bool = False) -> np.ndarray:
        preds = np.asarray(self.model(batch, training=False)).reshape(-1)
        if tta:
            flipped = np.ascontiguousarray(batch[:, :, ::-1, :])
            preds_flip = np.asarray(self.model(flipped, training=False)).reshape(-1)
            preds = 0.5 * (preds + preds_flip)
        return preds

    # ------------------------------------------------------------------ #
    def predict(
        self,
        image: Any,
        apply_segmentation: bool = False,
        return_gradcam: bool = True,
        gradcam_method: str = "gradcam++",
        tta: bool = False,
    ) -> dict[str, Any]:
        """Run the full pipeline on one image and return a result dictionary."""
        started = time.perf_counter()

        rgb = to_rgb_array(image)

        # Segmentation is always computed: it powers the OOD guard and previews,
        # even when it is not applied to the classifier input.
        seg = segment_leaf(rgb)
        seg_overlay = segmentation_overlay(rgb, seg)

        # Crop to the leaf rather than blacking out the background. The raw HSV
        # mask drops grey/dark blight lesions (low saturation), which are exactly
        # the evidence the classifier needs — masking cut accuracy from 97.8% to
        # 79.9% in our ablation, while cropping kept it at 97.2%.
        model_input_rgb = seg.cropped_rgb if (apply_segmentation and seg.cropped_rgb is not None) else rgb
        batch = prepare_input(model_input_rgb, size=IMG_SIZE)

        probs = self._probabilities(batch, tta=tta)
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        entropy = normalised_entropy(probs)
        level = uncertainty_level(confidence, entropy)

        order = np.argsort(probs)[::-1]
        top3 = [
            {
                "class": self.class_names[i],
                "display": DISPLAY_NAMES.get(self.class_names[i], self.class_names[i]),
                "probability": float(probs[i]),
            }
            for i in order[:3]
        ]

        is_ood = False
        ood_reason = None
        if not seg.is_leaf:
            is_ood = True
            ood_reason = "Very little leaf-like area detected — this may not be a potato leaf."
        elif confidence < CONFIDENCE_THRESHOLD or entropy > OOD_ENTROPY_THRESHOLD:
            is_ood = True
            ood_reason = "The model is unsure — the image may be outside the three known classes."

        gradcam_overlay = None
        gradcam_raw = None
        if return_gradcam and not is_ood:
            try:
                cam, _ = compute_heatmap(
                    self.model, batch, pred_index=pred_idx, method=gradcam_method
                )
                gradcam_overlay, gradcam_raw = overlay_heatmap(model_input_rgb, cam)
            except Exception as exc:  # pragma: no cover - defensive
                gradcam_overlay = None
                gradcam_raw = None
                ood_reason = ood_reason or f"Grad-CAM failed: {exc}"

        latency_ms = (time.perf_counter() - started) * 1000.0

        return {
            "prediction": self.class_names[pred_idx],
            "display_prediction": DISPLAY_NAMES.get(self.class_names[pred_idx], self.class_names[pred_idx]),
            "description": CLASS_DESCRIPTIONS.get(self.class_names[pred_idx], ""),
            "confidence": confidence,
            "entropy": entropy,
            "uncertainty_level": level,
            "probabilities": {
                self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))
            },
            "top3": top3,
            "is_ood": is_ood,
            "ood_reason": ood_reason,
            "gradcam_overlay": gradcam_overlay,
            "gradcam_raw": gradcam_raw,
            "gradcam_method": gradcam_method,
            "segmentation": {
                "coverage": seg.coverage,
                "is_leaf": seg.is_leaf,
                "mask": seg.mask,
                "bbox": seg.bbox,
                "masked_rgb": seg.masked_rgb,
                "cropped_rgb": seg.cropped_rgb,
                "overlay": seg_overlay,
            },
            "used_segmentation": bool(apply_segmentation),
            "used_tta": bool(tta),
            "latency_ms": latency_ms,
        }


def available_models(models_dir: str | Path | None = None) -> list[Path]:
    """List trained ``.keras`` models in the models directory."""
    from .config import MODELS_DIR

    directory = Path(models_dir) if models_dir else MODELS_DIR
    if not directory.exists():
        return []
    return sorted(directory.glob("*.keras"))
