# Slides Outline (10–12 slides)

1. **Title** — Explainable Potato Disease Classification. Team names.
2. **Problem** — Potato diseases cost yield; early detection matters. The old model was too
   simple and only reported accuracy.
3. **Dataset** — PlantVillage subset: 1,000 / 1,000 / 152. Show the imbalance. Say why accuracy
   alone is misleading.
4. **Approach** — Transfer learning with EfficientNetB0; two-stage fine-tuning. Architecture
   diagram.
5. **Honest evaluation** — Stratified split, class weights, macro F1, per-class recall,
   confusion matrix.
6. **Explainable AI** — What Grad-CAM++ does; example heatmaps. "The model looks at the
   lesions, not the background."
7. **Segmentation** — HSV leaf detection; raw vs. crop vs. mask ablation (97.8% / 97.2% /
   79.9%). Explain why the mask failed: it removed grey/dark lesions. Honest negative result.
8. **Trustworthy AI** — Uncertainty badge, OOD guard (show a rejected non-leaf image), and
   robustness chart.
9. **Demo** — Live Streamlit walkthrough (or recorded fallback). Upload → predict → explain.
10. **Results** — 96.6% accuracy, 93.9% macro F1, per-class recall, robustness table
    (noise 86.7% is the weak spot).
11. **Limitations & future work** — Clean data, three classes, field validation, calibration.
12. **Conclusion** — Not just a classifier: an explainable, uncertainty-aware system. Q&A.

## Speaker tips

- Put the Grad-CAM heatmap on screen early; it is the most memorable visual.
- Show one *wrong* prediction and its heatmap — honesty scores points.
- Keep the live demo under 3 minutes and have a recorded video ready.
