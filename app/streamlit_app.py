"""Explainable Potato Disease Classification - Streamlit demo.

Run locally:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st

# Make the project root importable when launched via `streamlit run app/...`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    DATA_DIR,
    DISPLAY_NAMES,
    MODELS_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
)
from src.gradcam import compute_heatmap, overlay_heatmap  # noqa: E402
from src.preprocess import prepare_input, to_rgb_array  # noqa: E402

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Potato Disease XAI",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
    .hero {
        background: linear-gradient(120deg, #E8F5E9 0%, #F1F8E9 60%, #FFFFFF 100%);
        border: 1px solid #DCE8DC;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 2rem; color: #1B5E20;}
    .hero p {margin: .35rem 0 0; color: #33503A;}
    .pill {
        display: inline-block; padding: .18rem .6rem; border-radius: 999px;
        background: #E8F5E9; color: #2E7D32; font-size: .8rem;
        border: 1px solid #C8E6C9; margin-right: .35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_predictor(path: str):
    from src.inference import PotatoDiseasePredictor

    return PotatoDiseasePredictor(path)


@st.cache_data(show_spinner=False)
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def sample_images() -> dict[str, str]:
    """One example image per class.

    Prefers the full local dataset; falls back to the small committed `samples/`
    folder so the buttons still work on a deployed app without the dataset.
    """
    samples: dict[str, str] = {}
    for cls in CLASS_NAMES:
        folder = DATA_DIR / cls
        if folder.exists():
            files = sorted(
                p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if files:
                samples[cls] = str(files[0])
                continue
        fallback = SAMPLES_DIR / f"{cls}.jpg"
        if fallback.exists():
            samples[cls] = str(fallback)
    return samples


def model_files() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.keras"))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Controls")

    files = model_files()
    if files:
        chosen = st.selectbox(
            "Model",
            options=files,
            format_func=lambda p: p.stem,
        )
    else:
        chosen = None

    st.subheader("Explainability")
    apply_segmentation = st.toggle(
        "Apply leaf segmentation", value=False,
        help="Crop to the detected leaf before classification (background removal).",
    )
    show_gradcam = st.toggle("Show Grad-CAM", value=True)
    gradcam_method = st.radio(
        "Grad-CAM variant",
        options=["gradcam++", "gradcam"],
        format_func=lambda m: "Grad-CAM++" if m == "gradcam++" else "Grad-CAM",
        horizontal=True,
    )
    use_tta = st.toggle(
        "Test-time augmentation", value=False,
        help="Average the prediction over the original and a horizontally flipped image.",
    )

    st.divider()
    st.subheader("Try a sample")
    samples = sample_images()
    if samples:
        for cls, path in samples.items():
            if st.button(DISPLAY_NAMES.get(cls, cls), width="stretch"):
                st.session_state["sample_path"] = path
                st.rerun()
    else:
        st.caption("Dataset not found locally — upload an image instead.")

    if st.session_state.get("sample_path"):
        if st.button("Clear selection", width="stretch"):
            st.session_state["sample_path"] = None
            st.rerun()

    st.divider()
    st.caption(
        "EfficientNetB0 · transfer learning · Grad-CAM++ · HSV segmentation · "
        "uncertainty-aware OOD guard"
    )


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
      <h1>🥔 Explainable Potato Disease Classification</h1>
      <p>Upload a potato leaf photo. The model predicts the disease and shows
      <b>where it looked</b> to decide.</p>
      <div style="margin-top:.6rem">
        <span class="pill">EfficientNetB0</span>
        <span class="pill">Grad-CAM++</span>
        <span class="pill">Leaf segmentation</span>
        <span class="pill">Uncertainty-aware</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Upload a leaf image (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    help="Max 15 MB.",
)

image = None
image_source = None

if uploaded is not None:
    image = to_rgb_array(uploaded.read())
    image_source = "upload"
elif st.session_state.get("sample_path"):
    image = to_rgb_array(st.session_state["sample_path"])
    image_source = "sample"

predictor = None
if chosen is not None:
    try:
        predictor = load_predictor(str(chosen))
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Could not load model: {exc}")

if predictor is None:
    st.info(
        "**No trained model found in `models/`.**\n\n"
        "1. Open `notebooks/train_efficientnet.ipynb` in Google Colab.\n"
        "2. Run all cells to train EfficientNetB0.\n"
        "3. Download `efficientnetb0.keras` into the `models/` folder.\n\n"
        "Then reload this page — the app will come alive."
    )


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_predict, tab_explain, tab_about = st.tabs(
    ["🔍 Predict", "🧠 Explainability", "ℹ️ About"]
)

# ------------------------------- Predict ----------------------------------- #
with tab_predict:
    if image is None:
        st.caption("Upload an image or pick a sample from the sidebar to begin.")
    elif predictor is None:
        st.caption("A trained model is required to run a prediction.")
    else:
        with st.spinner("Analysing leaf..."):
            result = predictor.predict(
                image,
                apply_segmentation=apply_segmentation,
                return_gradcam=show_gradcam,
                gradcam_method=gradcam_method,
                tta=use_tta,
            )

        if result["is_ood"]:
            st.warning(
                f"**Outside distribution:** {result['ood_reason']}\n\n"
                "The prediction below should not be trusted."
            )

        # Result summary card
        left, mid, right = st.columns([2, 1, 1])
        with left:
            st.subheader(result["display_prediction"])
            st.caption(result["description"])
        with mid:
            st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        with right:
            st.metric("Latency", f"{result['latency_ms']:.0f} ms")

        level = result["uncertainty_level"]
        if level == "Low":
            st.success(f"Uncertainty: **Low** · entropy {result['entropy']:.2f} — the model is confident.")
        elif level == "Medium":
            st.warning(f"Uncertainty: **Medium** · entropy {result['entropy']:.2f} — treat with some caution.")
        else:
            st.error(f"Uncertainty: **High** · entropy {result['entropy']:.2f} — consider expert review.")

        # Images
        cols = st.columns(3)
        with cols[0]:
            st.caption("Input" + (" (segmented)" if result["used_segmentation"] else ""))
            shown = result["segmentation"]["cropped_rgb"] if result["used_segmentation"] else image
            st.image(shown if shown is not None else image, width="stretch")
        with cols[1]:
            st.caption("Leaf segmentation")
            overlay = result["segmentation"]["overlay"]
            st.image(overlay if overlay is not None else image, width="stretch")
            st.caption(f"Leaf coverage: {result['segmentation']['coverage'] * 100:.0f}%")
        with cols[2]:
            st.caption(
                "Grad-CAM++ explanation"
                if result["gradcam_method"] == "gradcam++"
                else "Grad-CAM explanation"
            )
            if result["gradcam_overlay"] is not None:
                st.image(result["gradcam_overlay"], width="stretch")
            else:
                st.caption("Not available for this prediction.")

        st.divider()
        st.subheader("Class probabilities")
        for item in result["top3"]:
            st.write(f"**{item['display']}** — {item['probability'] * 100:.1f}%")
            st.progress(min(max(item["probability"], 0.0), 1.0))

        with st.expander("Raw result (JSON)"):
            serialisable = {
                k: v
                for k, v in result.items()
                if k
                not in {
                    "gradcam_overlay",
                    "gradcam_raw",
                    "segmentation",
                }
            }
            st.json(serialisable)

# ---------------------------- Explainability -------------------------------- #
with tab_explain:
    st.subheader("Why did the model decide that?")
    st.write(
        "Grad-CAM highlights the image regions that contributed most to the "
        "predicted class. Grad-CAM++ uses higher-order gradients and often gives "
        "cleaner, more localised maps. Compare them below."
    )

    if image is None:
        st.caption("Upload an image or pick a sample from the sidebar to generate explanations.")
    elif predictor is None:
        st.caption("A trained model is required to generate explanations.")
    else:
        with st.spinner("Generating explanations..."):
            batch = prepare_input(image)
            probs = np.asarray(predictor.model(batch, training=False)).reshape(-1)
            idx = int(np.argmax(probs))

            c1, c2, c3 = st.columns(3)
            with c1:
                st.caption(f"Input — predicted **{DISPLAY_NAMES[CLASS_NAMES[idx]]}**")
                st.image(image, width="stretch")
            for col, method, label in (
                (c2, "gradcam", "Grad-CAM"),
                (c3, "gradcam++", "Grad-CAM++"),
            ):
                cam, _ = compute_heatmap(
                    predictor.model, batch, pred_index=idx, method=method
                )
                overlay, _ = overlay_heatmap(image, cam)
                with col:
                    st.caption(label)
                    st.image(overlay, width="stretch")

        st.divider()
        st.markdown(
            """
            **How to read it:** bright (red/yellow) regions pushed the model toward
            the predicted class; blue regions were ignored. A trustworthy model
            should focus on the leaf lesions, not the background.
            """
        )

        gallery = REPORTS_DIR / "gradcam"
        if gallery.exists():
            pngs = sorted(gallery.glob("*.png"))
            if pngs:
                st.subheader("Saved explanation gallery")
                for i in range(0, len(pngs), 3):
                    row = st.columns(3)
                    for col, png in zip(row, pngs[i : i + 3]):
                        with col:
                            st.image(str(png), caption=png.stem, width="stretch")

# -------------------------------- About ------------------------------------- #
with tab_about:
    st.subheader("Project overview")
    st.write(
        "A transfer-learned EfficientNetB0 classifies potato leaves into three "
        "classes: **Early blight**, **Late blight**, and **Healthy**. The system is "
        "designed to be *trustworthy*, not just accurate: it explains its decisions "
        "with Grad-CAM++, estimates its own uncertainty, rejects images that do not "
        "look like potato leaves, and is stress-tested under real-world corruptions."
    )

    st.subheader("Pipeline")
    st.code(
        "Leaf photo\n"
        "  -> optional HSV leaf segmentation\n"
        "  -> resize 224x224\n"
        "  -> EfficientNetB0 (transfer learning, fine-tuned)\n"
        "  -> prediction + confidence + entropy\n"
        "  -> Grad-CAM++ explanation\n"
        "  -> Streamlit UI",
        language="text",
    )

    st.subheader("Classes")
    for cls in CLASS_NAMES:
        st.markdown(f"**{DISPLAY_NAMES[cls]}** — {CLASS_DESCRIPTIONS[cls]}")

    st.subheader("Dataset")
    st.write(
        "PlantVillage potato subset: 2,152 images across three classes "
        "(1,000 Early blight, 1,000 Late blight, 152 Healthy). The class imbalance "
        "is handled with a stratified split and class weights, and reported with "
        "macro F1 and per-class recall rather than accuracy alone."
    )

    metrics = load_json(REPORTS_DIR / "metrics.json")
    if metrics:
        st.subheader("Measured performance")
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        c2.metric("Macro F1", f"{metrics['macro_f1'] * 100:.1f}%")
        c3.metric("Macro recall", f"{metrics['macro_recall'] * 100:.1f}%")

        per_class = metrics.get("per_class", {})
        if per_class:
            st.caption("Per-class recall — the healthy class has perfect recall but weaker precision.")
            for cls in CLASS_NAMES:
                stats = per_class.get(cls, {})
                if stats:
                    st.write(
                        f"**{DISPLAY_NAMES[cls]}** — recall {stats.get('recall', 0) * 100:.1f}%, "
                        f"precision {stats.get('precision', 0) * 100:.1f}%, "
                        f"F1 {stats.get('f1-score', 0) * 100:.1f}%"
                    )
                    st.progress(float(stats.get("f1-score", 0)))

        with st.expander("Confusion matrix and robustness charts"):
            for name in ("confusion_matrix.png", "robustness.png"):
                chart = REPORTS_DIR / name
                if chart.exists():
                    st.image(str(chart), caption=name.replace("_", " ").replace(".png", ""),
                             width="stretch")

        ablation = load_json(REPORTS_DIR / "segmentation_ablation.json")
        if ablation:
            st.caption(
                "Segmentation ablation: "
                f"raw {ablation['raw']['accuracy'] * 100:.1f}% → "
                f"segmented {ablation['segmented']['accuracy'] * 100:.1f}%"
            )
    else:
        st.caption("Run the training notebook to populate measured results in `reports/`.")

    st.subheader("Limitations")
    st.markdown(
        "- PlantVillage images are clean, studio-like photos; real field photos are harder.\n"
        "- The model only knows three classes — the OOD guard is a safety net, not a guarantee.\n"
        "- Grad-CAM is a coarse, approximate explanation, not a lesion segmentation.\n"
        "- Not a substitute for professional agronomic diagnosis."
    )

    st.subheader("Tech stack")
    st.markdown(
        "TensorFlow / Keras 3 · EfficientNetB0 · OpenCV · scikit-learn · "
        "Matplotlib · Streamlit · Google Colab"
    )
