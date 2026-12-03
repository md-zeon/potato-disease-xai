"""Generate a Grad-CAM / Grad-CAM++ gallery for the app and report.

Usage:
    python scripts/generate_gradcam_gallery.py --model models/efficientnetb0.keras

Writes one image per class per method into reports/gradcam/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DATA_DIR, DEFAULT_MODEL_PATH, REPORTS_DIR  # noqa: E402
from src.gradcam import compute_heatmap, overlay_heatmap  # noqa: E402
from src.preprocess import prepare_input, to_rgb_array  # noqa: E402


def first_image(folder: Path) -> Path | None:
    if not folder.exists():
        return None
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return p
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "gradcam")
    args = parser.parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model, compile=False)
    args.out.mkdir(parents=True, exist_ok=True)

    for cls in CLASS_NAMES:
        path = first_image(args.data_dir / cls)
        if path is None:
            print(f"[skip] no image for {cls}")
            continue
        rgb = to_rgb_array(path)
        batch = prepare_input(rgb)
        probs = np.asarray(model(batch, training=False)).reshape(-1)
        idx = int(np.argmax(probs))

        panels = [rgb]
        for method in ("gradcam", "gradcam++"):
            cam, _ = compute_heatmap(model, batch, pred_index=idx, method=method)
            overlay, _ = overlay_heatmap(rgb, cam)
            panels.append(overlay)

        combined = np.concatenate(panels, axis=1)
        out_path = args.out / f"{cls}.png"
        Image.fromarray(combined).save(out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
