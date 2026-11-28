"""MaritimeSim2Real mission-control dashboard.

    streamlit run dashboard/app.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402

import core  # noqa: E402  (also chdirs to the project root)
import ui  # noqa: E402
from views import data, inspector, label, overview, results, train  # noqa: E402

st.set_page_config(page_title="MaritimeSim2Real · Mission Control", page_icon="⚓", layout="wide",
                   initial_sidebar_state="expanded")
ui.setup()

pages = [
    st.Page(overview.render, title="Mission", icon=":material/sailing:", default=True),
    st.Page(data.render, title="Data", icon=":material/photo_library:", url_path="data"),
    st.Page(train.render, title="Train", icon=":material/rocket_launch:", url_path="train"),
    st.Page(results.render, title="Results", icon=":material/insights:", url_path="results"),
    st.Page(inspector.render, title="Inspect", icon=":material/center_focus_strong:", url_path="inspect"),
    st.Page(label.render, title="Label", icon=":material/label:", url_path="label"),
]
st.session_state["_pages"] = {p.url_path: p for p in pages}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown('<div class="brand">Maritime<span>Sim2Real</span></div>'
                '<div class="muted" style="font-size:.82rem;margin-bottom:14px">Synthetic → real naval imagery, '
                'with almost no labels</div>', unsafe_allow_html=True)
    ready_real = core.dataset_ready("real_lite") or core.dataset_ready("real")
    job = core.job_info("train")
    chips = [ui.pill("good", "Real photos ready") if ready_real else ui.pill("warning", "Real photos missing"),
             ui.pill("good", "Synthetic source ready") if core.dataset_ready("synthetic_gos")
             else ui.pill("warning", "Synthetic source missing")]
    if job and job["running"]:
        chips.append(ui.pill("info", f"Training: {job.get('preset', job['name'])}"))
    n_runs = len(core.list_runs())
    chips.append(ui.pill("good" if n_runs else "warning", f"{n_runs} finished run{'s' if n_runs != 1 else ''}"))
    st.markdown("<div style='display:flex;flex-direction:column;gap:8px;align-items:flex-start'>"
                + "".join(chips) + "</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted' style='font-size:.75rem;margin-top:18px'>Real photos: Kaggle “Game of Deep "
                "Learning: Ship datasets” (6,252 labelled photos, 5 classes).</div>", unsafe_allow_html=True)

nav.run()
