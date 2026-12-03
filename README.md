# 🥔 Explainable Potato Disease Classification

A transfer-learned **EfficientNetB0** classifier for potato leaf disease that explains its
decisions with **Grad-CAM++**, isolates the leaf with **HSV segmentation**, flags its own
**uncertainty**, rejects **out-of-distribution** images, and is stress-tested under
real-world corruptions — wrapped in a polished **Streamlit** demo.

> Built for a 2026 AI course project: accuracy alone is no longer enough; the model has to
> be *explainable* and *trustworthy*.

---

## The problem

The classic codebasics potato-disease notebook is ~6 years old, uses a tiny custom CNN, and
reports accuracy on an imbalanced dataset (1,000 / 1,000 / 152). That is no longer a strong
submission. This project replaces it with a modern transfer-learning pipeline and, more
importantly, adds the parts that demonstrate understanding:

- **Explainable AI** — Grad-CAM++ shows *where* the model looked.
- **Segmentation** — classical OpenCV leaf masking, with a raw-vs-segmented ablation.
- **Uncertainty** — the model says when it is unsure.
- **OOD guard** — it refuses to guess on non-potato-leaf images.
- **Robustness** — performance under blur, noise, and lighting changes is measured.

## Pipeline

```
Leaf photo
   │
   ├─ optional HSV leaf segmentation  (background removal)
   │
   ├─ resize 224×224, raw RGB
   │
   ├─ EfficientNetB0 (ImageNet → fine-tuned on PlantVillage)
   │
   ├─ softmax prediction + confidence + normalised entropy
   │
   ├─ Grad-CAM++ heatmap ("why?")
   │
   └─ Streamlit UI
```

## Features

| Feature | What it does |
|---|---|
| EfficientNetB0 transfer learning | Strong accuracy-per-parameter; two-stage fine-tuning |
| Grad-CAM++ | Localised heatmap of the evidence behind a prediction |
| Grad-CAM comparison | Side-by-side classic vs. ++ in the Explainability tab |
| HSV leaf segmentation | Removes background; toggleable in the UI |
| Segmentation ablation | Reports raw vs. segmented accuracy honestly |
| Uncertainty badge | Confidence + entropy → Low / Medium / High trust |
| OOD guard | Flags images that don't look like potato leaves |
| Robustness evaluation | Accuracy under brightness, noise, and blur corruption |
| Model card + viva pack | Documentation for the presentation and defence |

## Results

Results from the held-out test set (323 images) after running
`notebooks/train_efficientnet.ipynb` on Colab. Full details in `reports/metrics.json`.

| Metric | Value |
|---|---|
| Test accuracy | **96.6%** |
| Macro F1 | **93.9%** |
| Macro recall | 97.6% |
| Macro precision | 91.3% |
| Early blight recall | 98.0% |
| Late blight recall | 94.7% |
| Healthy recall | 100% |

**Honest finding:** the healthy class has 100% recall but only 76.7% precision — seven
late-blight leaves were predicted healthy. This is why macro F1 and the confusion matrix
matter: plain accuracy (96.6%) hides that error entirely.

| Corruption | Accuracy |
|---|---|
| Clean | 96.6% |
| Brightness +30% | 95.4% |
| Brightness −30% | 94.1% |
| Gaussian noise 10% | 86.7% |
| Blur 7×7 | 95.0% |

The class imbalance is handled with a **stratified 70/15/15 split** (1,506 / 323 / 323)
and **class weights**, and reported with **macro F1 and per-class recall** — not accuracy
alone.

### Segmentation ablation

Measured on the test split with the app's PIL preprocessing (`reports/segmentation_ablation.json`):

| Input | Accuracy | Late blight recall |
|---|---|---|
| Raw image (default) | 97.8% | 98.0% |
| Cropped to leaf (app toggle) | 97.2% | 96.7% |
| Masked to leaf, black background | 79.9% | 63.3% |

**Why the black-background mask failed:** the HSV threshold keeps green and yellow/brown
tissue but drops the grey/dark lesions of late blight. Zeroing those pixels removes the
evidence the model needs. The app therefore **crops** to the leaf (keeping every pixel inside
the bounding box) instead of masking; the mask is still used for the outline overlay and the
OOD coverage check. The 97.8% here vs 96.6% above is the same split but different JPEG decode
(PIL in the app vs TensorFlow in the notebook), not a different test set.

> Segmentation does not improve accuracy on clean PlantVillage photos. Its value is for
> cluttered real-world images and for detecting "not a leaf" inputs — an honest negative
> result that we report rather than hide.

## Repository structure

```
.
├── app/streamlit_app.py        # the demo
├── src/
│   ├── config.py               # paths, classes, thresholds
│   ├── preprocess.py           # image loading + model input
│   ├── segmentation.py         # HSV leaf masking + OOD coverage
│   ├── gradcam.py              # Grad-CAM / Grad-CAM++
│   ├── uncertainty.py          # entropy, MC-Dropout
│   └── inference.py            # end-to-end predictor
├── notebooks/
│   ├── train_efficientnet.ipynb  # Colab training + evaluation
│   └── baseline_legacy.ipynb     # original codebasics-style notebook (archive)
├── scripts/                    # standalone evaluation helpers
├── tests/                      # regression test for nested-model Grad-CAM
├── models/                     # efficientnetb0.keras (committed)
├── reports/                    # metrics, charts, Grad-CAM gallery
├── samples/                    # one example image per class (for the demo)
├── docs/                       # model card, viva pack, slides, demo script, deploy
├── data/PlantVillage/          # local dataset (git-ignored)
├── Dockerfile                  # optional Hugging Face Docker Space image
├── runtime.txt                 # pins Python 3.12 on Streamlit Cloud
└── requirements.txt
```

## Quickstart

### 1. Train (Google Colab, free T4)

1. Zip the `data/PlantVillage` folder and upload it to Google Drive as `PlantVillage.zip`.
2. Open `notebooks/train_efficientnet.ipynb` in Colab.
3. Runtime → Change runtime type → **T4 GPU**, then Run all.
4. Download `efficientnetb0.keras`, `metrics.json`, `confusion_matrix.png`, and
   `robustness.png` from `MyDrive/potato-disease-xai/`.

### 2. Run the app locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Put `efficientnetb0.keras` in `models/` and the report files in `reports/`.

### 3. Deploy

See [`docs/deploy.md`](docs/deploy.md) for the full guide. Short version:

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app → connect the repo.
3. Main file: `app/streamlit_app.py`.
4. Deploy. If the free tier runs out of memory loading TensorFlow, use the included
   `Dockerfile` on a Hugging Face Docker Space (16 GB RAM).

## Dataset

PlantVillage potato subset — 2,152 images:

| Class | Images |
|---|---|
| Early blight | 1,000 |
| Late blight | 1,000 |
| Healthy | 152 |

The dataset is **not committed** (see `.gitignore`). For Colab, upload a zip to Drive.

## Tech stack

Python · TensorFlow / Keras 3 · EfficientNetB0 · OpenCV · scikit-learn · Matplotlib ·
Streamlit · Google Colab

## Limitations

- PlantVillage images are clean and studio-like; real field photos are harder.
- The model knows only three classes — the OOD guard is a safety net, not a guarantee.
- Grad-CAM is a coarse, approximate explanation, not lesion segmentation.
- Not a substitute for professional agronomic diagnosis.

## Documentation

- [`docs/model_card.md`](docs/model_card.md) — intended use, data, metrics, ethics
- [`docs/viva_pack.md`](docs/viva_pack.md) — likely questions and answers
- [`docs/slides_outline.md`](docs/slides_outline.md) — presentation structure
- [`docs/demo_script.md`](docs/demo_script.md) — live demo walkthrough
- [`docs/deploy.md`](docs/deploy.md) — local, Streamlit Cloud, and Docker deployment

## Credits

Baseline inspired by the codebasics potato-disease tutorial. This project extends it with
transfer learning, explainable AI, segmentation, uncertainty, OOD detection, robustness
testing, and a Streamlit interface.

## License

For coursework use. Dataset: PlantVillage (open).
