# MaritimeSim2Real

Transfers ship-recognition models trained on **synthetic maritime scenes** to **real naval photos**, with almost no manual labels.
A procedural simulator renders unlimited labelled vessels (cargo, carrier, cruise, military, tanker).
Domain randomisation, Fourier domain adaptation, CDAN/CORAL feature alignment and mean-teacher self-training close the sim-to-real gap with zero real labels.
Active learning then asks a human to label only the few most informative real photos (here, 60 of 1,000).
A Streamlit dashboard downloads the real Kaggle "Game of Ships" photos, trains live, compares methods, and explains predictions with Grad-CAM.

**Tech stack:** Python, PyTorch, torchvision (MobileNetV3 / ResNet-18), scikit-learn.
**Dashboard:** Streamlit, Plotly; real data via the Kaggle API.

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open http://localhost:8501. On the **Data** page, paste your Kaggle API token and click **Download & prepare**. Then click **Start training** on the **Train** page.

More detail: [docs/DETAILS.md](docs/DETAILS.md)
