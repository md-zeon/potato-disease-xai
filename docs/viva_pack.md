# Viva Pack — Explainable Potato Disease Classification

Use this to understand the project well enough to teach it and defend it.

---

## 1. The 60-second explanation

> "We classify potato leaves into Early blight, Late blight, or Healthy using EfficientNetB0,
> a pretrained CNN that we fine-tuned on PlantVillage. But accuracy alone is misleading: the
> dataset is imbalanced and the images are clean, so a high score can hide real weaknesses.
> We therefore made the system *trustworthy*. It shows a Grad-CAM++ heatmap explaining which
> pixels drove each prediction, it estimates its own uncertainty from the prediction entropy,
> it refuses to guess when the image doesn't look like a potato leaf, and we stress-test it
> under blur, noise, and lighting changes. The Streamlit app ties it together: upload a leaf,
> see the prediction, the confidence, the explanation, and the segmentation."

---

## 2. Core questions

**Q: Why EfficientNetB0 and not a custom CNN?**
A: Transfer learning from ImageNet gives strong features with far less data and training time.
EfficientNetB0 has the best accuracy-per-parameter among practical backbones and trains
comfortably on a free Colab T4. A small custom CNN (the old version) underfits the problem and
was the specific criticism we set out to address.

**Q: What is transfer learning?**
A: Taking a model trained on a large dataset (ImageNet) and reusing its learned features. We
freeze the convolutional base, train a new classifier head, then unfreeze the top layers and
fine-tune with a small learning rate.

**Q: Why two-stage training?**
A: Stage 1 trains the new head without destroying pretrained features. Stage 2 fine-tunes the
top of the backbone at a low learning rate so the features adapt to leaves without catastrophic
forgetting.

**Q: Why macro F1 instead of accuracy?**
A: The classes are imbalanced (1,000 / 1,000 / 152). A model can score high accuracy while
ignoring the healthy class. Macro F1 weights all classes equally and exposes that.

**Q: How did you handle class imbalance?**
A: Stratified 70/15/15 split, class weights inversely proportional to frequency, and per-class
metrics in the report.

**Q: What is Grad-CAM?**
A: Gradient-weighted Class Activation Mapping. It takes the gradients of the predicted class
score with respect to the last convolutional feature maps, averages them into channel weights,
and produces a heatmap showing which spatial regions mattered.

**Q: What is Grad-CAM++ and why use it?**
A: A variant that uses second- and third-order gradients to weight channels, giving cleaner,
more localised maps — the 2025–2026 plant-disease literature reports it as more consistent than
plain Grad-CAM. We show both in the app for comparison.

**Q: What does the heatmap prove?**
A: It shows *correlation* between regions and the prediction, not causation. It is evidence
that the model looks at lesions rather than background, but it is approximate.

**Q: How does segmentation work?**
A: Convert the image to HSV, threshold green (healthy tissue) and yellow/brown (lesions),
clean the mask with morphological operations, and keep the largest contour. The mask is used to
remove background and to estimate leaf coverage for the OOD guard.

**Q: Did segmentation improve accuracy?**
A: No — and we report that honestly. On the test split: raw 97.8%, cropped-to-leaf 97.2%,
black-background mask 79.9%. The mask dropped grey/dark late-blight lesions, so it destroyed
the very evidence the classifier needs (late blight recall fell from 98% to 63%). We therefore
changed the app to **crop** to the leaf instead of masking. The mask is still used for the
outline and the OOD leaf-coverage check. A negative result is a valid finding.

**Q: What were your actual results?**
A: 96.6% test accuracy, 93.9% macro F1, 97.6% macro recall. Early blight recall 98%, late
blight 94.7%, healthy 100%. Healthy precision was only 76.7% — seven late-blight leaves were
predicted healthy, which accuracy alone hides.

**Q: Which corruption hurt most?**
A: Gaussian noise: accuracy fell from 96.6% to 86.7%. Brightness ±30% and blur cost only
1–2 points. So the model is reasonably light-robust but sensitive to sensor noise.

**Q: Why does the ablation say 97.8% when the notebook says 96.6%?**
A: Same split and same model, but the notebook decodes JPEGs with TensorFlow and the app uses
Pillow. Tiny pixel differences flip a few borderline predictions. We mention this so the
numbers are reproducible rather than mysterious.

**Q: How do you estimate uncertainty?**
A: Normalised predictive entropy of the softmax output. Low entropy = the model concentrates
probability on one class. We map confidence + entropy to Low / Medium / High trust. MC-Dropout
is available as a stronger option.

**Q: How does the OOD guard work?**
A: Two signals: (1) the detected leaf must cover a minimum fraction of the image, and (2) the
prediction must be confident enough with low entropy (confidence ≥ 0.60 and entropy ≤ 0.65).
If either fails, the app warns that the image may be outside the three known classes.

**Q: How well does the uncertainty guard actually work?**
A: On the test set we measured it: the guard flags 3 of the 7 errors as suspicious while
warning on only 2.8% of correct images. So it is a useful safety net, not a guarantee — and we
report the number rather than claiming perfection. That is why the app also shows a
Low/Medium/High uncertainty badge.

**Q: What is robustness testing?**
A: We corrupt the test images (brightness ±30%, Gaussian noise, blur) and measure how accuracy
drops. It estimates how the model behaves outside the clean PlantVillage distribution.

**Q: Why is PlantVillage a weak benchmark?**
A: Its images are studio-like with uniform backgrounds, so models score very high. Real field
photos have clutter, lighting variation, occlusion, and different disease stages. We say this
explicitly rather than claiming real-world readiness.

**Q: What is the train/validation/test split used for?**
A: Train fits the weights, validation tunes and early-stops, test is touched only once for the
final honest estimate.

**Q: What is early stopping?**
A: Stop training when validation loss stops improving, and restore the best weights. It
prevents overfitting.

**Q: Why mix precision/recall/F1?**
A: Precision = of predicted positives, how many were right. Recall = of actual positives, how
many were found. F1 balances them. For disease detection, recall often matters most.

**Q: What are the limitations?**
A: Clean data, three classes only, approximate explanations, heuristic thresholds, and no
clinical/agronomic validation.

---

## 3. Architecture / code questions

**Q: How does the app load the model?**
A: `st.cache_resource` calls `PotatoDiseasePredictor`, which loads the `.keras` file once with
`tf.keras.models.load_model(..., compile=False)`. Caching prevents reloading on every rerun.

**Q: Why `compile=False`?**
A: We only need inference. Skipping compilation avoids needing the original optimizer/loss
configuration and speeds loading.

**Q: How is the Grad-CAM model built?**
A: `keras.Model(model.input, [last_conv_layer.output, model.output])`, then a `GradientTape`
differentiates the predicted class score w.r.t. the feature map.

**Q: Why raw [0, 255] inputs?**
A: Keras EfficientNet includes its own Rescaling and Normalization layers
(`include_preprocessing=True`), so it expects raw RGB. Training and inference use the same
convention.

**Q: What happens if the model file is missing?**
A: The app shows setup instructions instead of crashing; the inference class raises a clear
`FileNotFoundError`.

---

## 4. Likely trick questions

- *"Is 99% accuracy good?"* → Only if per-class recall is also good and the data is realistic.
  PlantVillage is easy; report the caveats.
- *"Could Grad-CAM be fooled?"* → Yes; it is approximate and can highlight spurious correlated
  regions. That is why we also check robustness and uncertainty.
- *"Why not a transformer?"* → Only 2,152 images; transformers are data-hungry and heavier for
  a 4-day Colab budget. EfficientNetB0 is the right trade-off.
- *"What would you do with more time?"* → Real field data, more classes, calibrated
  probabilities, MC-Dropout at scale, and a proper user study with agronomists.
