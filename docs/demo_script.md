# Live Demo Script (≈3 minutes)

## Before the presentation

- [ ] Model file in `models/efficientnetb0.keras`
- [ ] `streamlit run app/streamlit_app.py` already running and warmed up
- [ ] Three sample images ready: Early blight, Late blight, Healthy
- [ ] One **non-leaf** image ready (e.g. a pen or a face) for the OOD demo
- [ ] Backup screen recording ready in case of Wi-Fi/GPU issues
- [ ] Browser zoom set so text is readable on the projector

## Script

**1. Intro (20s)**
> "This is our potato leaf disease classifier. Upload a leaf and it tells you the disease —
> but more importantly, it shows you *why* and tells you when it's unsure."

**2. Healthy leaf (30s)**
- Click the "Healthy" sample.
- Point out: prediction, confidence, uncertainty badge (Low).
- Point to the Grad-CAM: "It focuses on the leaf surface, not the background."

**3. Early blight (40s)**
- Upload/sample Early blight.
- Show the heatmap lighting up the lesions.
- Toggle **segmentation** on: "We can isolate the leaf first; this matters for real photos."

**4. Explainability tab (30s)**
- Switch to Explainability.
- Show Grad-CAM vs Grad-CAM++ side by side.
- "Grad-CAM++ gives a tighter, more localised explanation — that's what recent papers report."

**5. OOD guard (30s)**
- Upload the non-leaf image.
- "The system refuses to guess: it says this doesn't look like a potato leaf. A normal
  classifier would have confidently picked a disease."

**6. Robustness (20s)**
- Show the robustness chart in About.
- "Under blur and lighting changes accuracy drops — that's the honest real-world picture."

**7. Close (10s)**
> "So it's not just a CNN. It explains itself, knows its limits, and is stress-tested."

## If something breaks

- Model won't load → show the backup recording and keep talking.
- Wrong prediction → turn it into a strength: open Explainability and discuss why.
- App slow → mention `st.cache_resource` loads the model once; first load is the slow one.
