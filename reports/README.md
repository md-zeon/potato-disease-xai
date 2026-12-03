# reports/

Generated artefacts from training and evaluation.

Put these here after running `notebooks/train_efficientnet.ipynb`:

- `metrics.json` — accuracy, macro F1, per-class report, confusion matrix, robustness
- `confusion_matrix.png` — test-set confusion matrix
- `robustness.png` — accuracy under corruptions
- `gradcam/` — saved Grad-CAM examples (optional, shown in the app gallery)
- `segmentation_ablation.json` — raw vs. segmented accuracy (from `scripts/`)

The app reads `metrics.json` and the `gradcam/` gallery when present.
