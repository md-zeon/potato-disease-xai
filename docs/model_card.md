# Model Card — Potato Disease Classifier

## Model details

- **Model:** EfficientNetB0, ImageNet pretrained, fine-tuned on PlantVillage potato leaves.
- **Task:** 3-class image classification.
- **Classes:** `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`.
- **Input:** RGB image, resized to 224×224, raw [0, 255] values.
- **Output:** softmax probabilities over the three classes, plus an entropy-based
  uncertainty score and a Grad-CAM++ explanation.
- **Framework:** TensorFlow / Keras 3.
- **Training:** Google Colab free T4. Two stages: frozen backbone, then fine-tune the top
  ~40 layers.

## Intended use

- **Primary:** educational demonstration of explainable, trustworthy image classification.
- **Secondary:** a decision-support prototype for identifying common potato leaf diseases
  from clear photographs.
- **Not intended for:** autonomous diagnosis or pesticide decisions without expert review.

## Training data

PlantVillage potato subset:

| Class | Images |
|---|---|
| Early blight | 1,000 |
| Late blight | 1,000 |
| Healthy | 152 |

Split: stratified 70% train / 15% validation / 15% test. Class weights compensate for the
under-represented healthy class.

## Evaluation

Metrics are produced by `notebooks/train_efficientnet.ipynb` on the held-out test set:

- Accuracy
- Macro precision / recall / F1
- Per-class precision / recall / F1
- Confusion matrix
- Robustness under brightness, Gaussian noise, and blur corruption

**Measured on the 323-image held-out test set** (`reports/metrics.json`):

| Metric | Value |
|---|---|
| Accuracy | 96.6% |
| Macro F1 | 93.9% |
| Macro precision | 91.3% |
| Macro recall | 97.6% |
| Early blight recall | 98.0% |
| Late blight recall | 94.7% |
| Healthy recall | 100% |

The healthy class has perfect recall but only 76.7% precision: seven late-blight leaves were
called healthy. A 96.6% accuracy figure hides that error, which is why macro F1 and a
per-class confusion matrix are reported.

**Robustness:** clean 96.6%, brightness +30% 95.4%, −30% 94.1%, blur 7×7 95.0%,
Gaussian noise 10% 86.7%. Noise is the dominant failure mode.

**Segmentation ablation:** raw 97.8%, cropped-to-leaf 97.2%, black-background mask 79.9%
(measured with the app's PIL preprocessing). The mask removes grey/dark lesions; cropping
keeps them, so the app crops.

**Uncertainty / OOD guard:** with thresholds confidence < 0.60 or entropy > 0.65, the guard
flags 3 of the 7 test errors and 2.8% of correct images. It is a safety net, not a guarantee.

## Ethical considerations

- Plant diseases affect food security and farmer livelihoods; a wrong prediction can lead
  to wrong treatment. This model is a **demonstration**, not a deployed advisory system.
- PlantVillage is geographically and visually narrow. Performance on real farm photos from
  other regions is expected to be lower; the robustness section quantifies part of this gap.
- The OOD guard reduces, but does not eliminate, confident wrong answers on unfamiliar
  inputs.

## Limitations

- Clean, studio-like training images.
- Only three classes; other diseases and crops are out of scope.
- Grad-CAM highlights correlated regions, not proven causal features.
- Uncertainty thresholds are heuristics tuned on the validation split.
