# scripts/

Standalone helpers run after training (locally or on Colab):

- `evaluate_segmentation.py` — raw vs. segmented accuracy on the test split →
  `reports/segmentation_ablation.json`
- `generate_gradcam_gallery.py` — Grad-CAM vs. Grad-CAM++ panels →
  `reports/gradcam/*.png` (shown in the app)

Both expect `models/efficientnetb0.keras` and the dataset in `data/PlantVillage/`.
