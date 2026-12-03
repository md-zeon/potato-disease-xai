# Deploying the demo

Three options, from most reliable to most public.

---

## A. Local (recommended for a live presentation)

The project already has a working Python 3.12 environment at `.venv/`.

```powershell
.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

Open <http://localhost:8501>. First load takes ~30–60 s while TensorFlow imports;
each prediction is ~2 s on CPU. Warm it up before the presentation.

If you ever need to recreate the environment:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

---

## B. Streamlit Community Cloud (public URL, free)

1. Push this repo to GitHub (already done).
2. Go to <https://share.streamlit.io> → **New app** → pick the repo.
3. Main file path: `app/streamlit_app.py`.
4. Open **Advanced settings** and set **Python version to 3.12**, then Deploy.

> **Important:** Community Cloud ignores `runtime.txt` for choosing Python. The
> version is selected in the "Advanced settings" dialog and **cannot be changed
> after deployment** — if the app is already deployed on Python 3.14, delete it and
> redeploy with Python 3.12. TensorFlow has no 3.14 wheels below 2.22, so the
> dependency install fails on 3.14 with:
>
> `tensorflow-cpu>=2.16,<2.21 has no wheels with a matching Python ABI tag (e.g. cp314)`

Notes:

- **Python 3.12** is required; this is the version the model and app were tested on.
- `requirements.txt` installs `tensorflow-cpu`. The model is 32 MB and the class
  examples live in `samples/`, so the app is self-contained without the dataset.
- If the free instance runs out of memory during TensorFlow import, use option C.

---

## C. Hugging Face Docker Space (more RAM)

Use this if Streamlit Cloud cannot load TensorFlow.

1. Create a new Space at <https://huggingface.co/new-space> → SDK **Docker**.
2. Clone the empty Space repo, then copy this project into it:
   - `app/`, `src/`, `models/`, `reports/`, `samples/`
   - `Dockerfile`, `requirements.txt`, `.streamlit/`
3. In the Space's `README.md`, add this frontmatter at the very top:

   ```yaml
   ---
   title: Potato Disease XAI
   emoji: 🥔
   colorFrom: green
   colorTo: gray
   sdk: docker
   app_port: 7860
   ---
   ```

4. Commit and push. The Dockerfile installs the dependencies and starts Streamlit
   on port 7860.

Build locally first if you want to check it:

```bash
docker build -t potato-xai .
docker run -p 7860:7860 potato-xai
```

---

## Presentation checklist

- [ ] App starts and the model loads
- [ ] One sample per class predicts correctly
- [ ] Grad-CAM / Grad-CAM++ panels render
- [ ] A non-leaf image triggers the OOD warning
- [ ] About tab shows the measured metrics and charts
- [ ] Recording or second tab ready as a fallback
