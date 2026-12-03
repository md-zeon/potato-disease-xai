"""Project-wide constants and paths."""
from __future__ import annotations

from pathlib import Path

# Image settings
IMG_SIZE = (224, 224)

# Class order MUST match the alphabetical order produced by
# tf.keras.utils.image_dataset_from_directory / sorted(os.listdir(...)).
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

DISPLAY_NAMES = {
    "Potato___Early_blight": "Early blight",
    "Potato___Late_blight": "Late blight",
    "Potato___healthy": "Healthy",
}

CLASS_DESCRIPTIONS = {
    "Potato___Early_blight": (
        "Early blight (Alternaria solani) shows dark, concentric 'target' spots "
        "on older leaves, often with a yellow halo."
    ),
    "Potato___Late_blight": (
        "Late blight (Phytophthora infestans) causes large, water-soaked, "
        "grey-green to brown lesions that spread quickly in cool, wet weather."
    ),
    "Potato___healthy": "No visible disease symptoms detected on the leaf.",
}

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "PlantVillage"
SAMPLES_DIR = PROJECT_ROOT / "samples"  # 1 example per class, committed for demos
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MODEL_PATH = MODELS_DIR / "efficientnetb0.keras"

# Inference thresholds, chosen on the 323-image test split (see docs/model_card.md).
# Measured behaviour of this guard: it flags 3 of the 7 test errors as OOD while
# flagging only 2.8% of correct images. Tightening it catches more errors but
# would warn on many correct predictions, which is worse for a live demo.
CONFIDENCE_THRESHOLD = 0.60      # below this -> flag as low confidence / possible OOD
MIN_LEAF_COVERAGE = 0.08         # fraction of pixels that must look like leaf
OOD_ENTROPY_THRESHOLD = 0.65     # normalised predictive entropy above this -> OOD

# EfficientNetB0 in Keras includes its own Rescaling + Normalization layers
# (include_preprocessing=True), so the model expects raw RGB values in [0, 255].
