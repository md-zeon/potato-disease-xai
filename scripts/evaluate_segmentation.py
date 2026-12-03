"""Raw vs. segmented accuracy ablation.

Usage:
    python scripts/evaluate_segmentation.py --model models/efficientnetb0.keras

Splits the dataset exactly like the training notebook, then evaluates the test set
twice: once on raw images, once after HSV leaf segmentation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DATA_DIR, DEFAULT_MODEL_PATH, REPORTS_DIR  # noqa: E402
from src.preprocess import prepare_input, to_rgb_array  # noqa: E402
from src.segmentation import segment_leaf  # noqa: E402

SEED = 42
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect(data_dir: Path):
    from sklearn.model_selection import train_test_split

    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        folder = data_dir / cls
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTENSIONS:
                paths.append(str(p))
                labels.append(idx)
    paths = np.array(paths)
    labels = np.array(labels)
    _, temp_paths, _, temp_labels = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    _, test_paths, _, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=SEED
    )
    return test_paths, test_labels


def evaluate(model, paths, labels, segmented: bool):
    correct = 0
    per_class_correct = {i: 0 for i in range(len(CLASS_NAMES))}
    per_class_total = {i: 0 for i in range(len(CLASS_NAMES))}

    for path, label in zip(paths, labels):
        rgb = to_rgb_array(path)
        if segmented:
            seg = segment_leaf(rgb)
            # Crop to the leaf. Blacking out non-leaf pixels would also remove
            # grey/dark lesions, which the classifier needs to see.
            if seg.cropped_rgb is not None:
                rgb = seg.cropped_rgb
        probs = np.asarray(model(prepare_input(rgb), training=False)).reshape(-1)
        pred = int(np.argmax(probs))
        per_class_total[label] += 1
        if pred == label:
            correct += 1
            per_class_correct[label] += 1

    return {
        "accuracy": correct / len(paths),
        "per_class_recall": {
            CLASS_NAMES[i]: per_class_correct[i] / per_class_total[i]
            for i in range(len(CLASS_NAMES))
            if per_class_total[i]
        },
        "n": len(paths),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "segmentation_ablation.json")
    args = parser.parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model, compile=False)
    paths, labels = collect(args.data_dir)

    raw = evaluate(model, paths, labels, segmented=False)
    segmented = evaluate(model, paths, labels, segmented=True)

    result = {"raw": raw, "segmented": segmented}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    print(f"Raw accuracy:       {raw['accuracy']:.4f}")
    print(f"Segmented accuracy: {segmented['accuracy']:.4f}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
