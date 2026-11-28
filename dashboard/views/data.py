import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import core
import ui

KAGGLE_URL = "https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets"


def render():
    ui.page_header("Data", "Synthetic renders are the labelled <b>source</b>; real Kaggle ship photos are the "
                           "<b>target</b>, and their labels stay hidden from training.")

    # ------------------------------------------------------------ status
    c = st.columns(3)
    for col, key in zip(c, ("synthetic_gos", "real", "real_lite")):
        name, path = core.DATASETS[key]
        counts = core.dataset_counts(key)
        total = sum(sum(v.values()) for v in counts.values())
        splits = sorted({s for v in counts.values() for s in v})
        detail = " · ".join(f"{s} {sum(v.get(s, 0) for v in counts.values()):,}" for s in splits)
        with col:
            ui.tile(name, f"{total:,}" if total else "–",
                    (ui.pill("good", "ready") + f"&nbsp; <span class='mono'>{path}</span><br>{detail}") if total
                    else ui.pill("warning", "not prepared yet"))

    # ------------------------------------------------------------ download
    ui.section("Get the real ship photos", "Kaggle “Game of Deep Learning: Ship datasets”: 6,252 labelled "
                                           "photos taken from survey boats")
    job = core.job_info("data")
    running = bool(job and job["running"])
    left, right = st.columns([1.05, 1])
    with left:
        if core.kaggle_ready():
            st.markdown(ui.pill("good", "Kaggle API token found"), unsafe_allow_html=True)
        else:
            st.markdown(ui.pill("warning", "Kaggle API token needed (free)"), unsafe_allow_html=True)
            st.markdown(
                "1. On [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token**, "
                "then copy the token it shows\n"
                "2. Paste it below. It is saved to `~/.kaggle/` on this machine only and never leaves it.")
            t_paste, t_file = st.tabs(["Paste token", "Upload kaggle.json (older accounts)"])
            with t_paste:
                with st.form("kaggle_token", border=False):
                    tok = st.text_input("Kaggle API token", type="password", placeholder="KGAT_…",
                                        label_visibility="collapsed")
                    if st.form_submit_button("Save token") and tok.strip():
                        _save_token(tok)
            with t_file:
                up = st.file_uploader("kaggle.json", type=["json"], label_visibility="collapsed")
                if up is not None:
                    _save_token(up.getvalue())
        st.write("")
        b1, b2 = st.columns(2)
        if b1.button("⬇ Download & prepare", type="primary", disabled=running or not core.kaggle_ready(),
                     width="stretch"):
            core.start_job("data", ["scripts/download_real_data.py"])
            st.rerun()
        with b2.popover("Use a zip instead", width="stretch"):
            st.markdown(f"Download the zip from [Kaggle]({KAGGLE_URL}) in your browser, then paste its path.")
            zp = st.text_input("Path to the .zip", placeholder=r"C:\Users\you\Downloads\archive.zip")
            if st.button("Prepare from zip", disabled=running or not zp):
                core.start_job("data", ["scripts/download_real_data.py", "--zip", zp.strip('"')])
                st.rerun()
    with right:
        _data_job_monitor()

    # ------------------------------------------------------------ distribution
    real_key = "real" if core.dataset_ready("real") else "real_lite" if core.dataset_ready("real_lite") else None
    if real_key:
        ui.section("Class balance", f"real target set · {core.DATASETS[real_key][1]}")
        counts = core.dataset_counts(real_key)
        fig = go.Figure()
        for split, color, name in (("pool", ui.C["ours"], "Unlabelled pool (labels hidden)"),
                                   ("test", ui.C["fewshot"], "Labelled test set")):
            fig.add_bar(y=core.CLASSES, x=[counts.get(c, {}).get(split, 0) for c in core.CLASSES],
                        orientation="h", name=name, marker=dict(color=color, line=dict(color=ui.SURFACE, width=2)),
                        hovertemplate="%{y}: %{x:,} photos<extra>" + name + "</extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(categoryorder="array", categoryarray=core.CLASSES[::-1])
        fig.update_xaxes(title="photos")
        ui.chart(ui.fig_layout(fig, height=260))

    # ------------------------------------------------------------ gallery
    ui.section("Source vs target", "same class, two very different worlds: this is the domain gap")
    real_root = ("data/real_lite/test" if core.dataset_ready("real_lite") else
                 "data/real/test" if core.dataset_ready("real") else None)
    seed = st.session_state.get("gallery_seed", 0)
    tabs = st.tabs([f"{core.CLASS_ICON[c]} {c.title()}" for c in core.CLASSES])
    for tab, cls in zip(tabs, core.CLASSES):
        with tab:
            st.caption(f"{cls}: {core.CLASS_NOTE[cls]}")
            st.markdown("**Synthetic renders** · labelled, unlimited")
            imgs = core.sample_images("data/synthetic_gos/sim/train", cls, 6, seed)
            if imgs:
                st.image(imgs, width=150)
            else:
                st.info("Synthetic source not rendered yet.")
            st.markdown("**Real photos** · the model never sees these labels")
            imgs = core.sample_images(real_root, cls, 6, seed) if real_root else []
            if imgs:
                st.image([Image.open(p).convert("RGB").resize((150, 150)) for p in imgs], width=150)
            else:
                st.info("Real photos not downloaded yet.")
    if st.button("🔀 Shuffle samples"):
        st.session_state["gallery_seed"] = seed + 1
        st.rerun()

    _domain_gap_lab(real_root)


def _save_token(raw):
    try:
        p = core.save_kaggle_token(raw)
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    st.toast(f"Token saved to {p}")
    st.rerun()


@st.fragment(run_every=2)
def _data_job_monitor():
    job = core.job_info("data")
    if not job:
        st.markdown("<div class='card'><h4>What happens</h4><p>① download ~150 MB from Kaggle → ② stratified "
                    "split into an unlabelled <b>pool</b> and a labelled <b>test</b> set (+ a 1,400-photo lite "
                    "subset for fast CPU runs) → ③ render 2,500 synthetic source images.</p></div>",
                    unsafe_allow_html=True)
        return
    log = core.read_log(job["log"])
    if job["running"]:
        st.markdown(ui.pill("info", "preparing data…"), unsafe_allow_html=True)
    elif "DATA READY" in log:
        st.markdown(ui.pill("good", "data ready"), unsafe_allow_html=True)
    else:
        st.markdown(ui.pill("critical", "failed: see log"), unsafe_allow_html=True)
    st.code(core.read_log(job["log"], tail=14) or "starting…", language=None)
    if not job["running"] and st.session_state.get("_data_was_running"):
        st.session_state["_data_was_running"] = False
        st.rerun(scope="app")
    st.session_state["_data_was_running"] = job["running"]


def _domain_gap_lab(real_root):
    import torch
    from sim2real import adaptation as A
    from sim2real.data import transforms as T

    ui.section("Domain gap lab", "see what the appearance-bridging stage does to a synthetic render")
    tgt_root = real_root or "data/synthetic/real_proxy/test"
    c = st.columns([1, 1, 1])
    cls = c[0].selectbox("Class", core.CLASSES, index=3, key="lab_cls")
    beta = c[1].slider("Fourier DA β (low-frequency band swapped)", 0.0, 0.15, 0.05, 0.01, key="lab_beta")
    dr = c[2].slider("Domain randomisation strength", 0.0, 1.0, 0.8, 0.1, key="lab_dr")
    seed = st.session_state.get("lab_seed", 3)
    src_p = core.sample_images("data/synthetic_gos/sim/train", cls, 1, seed)
    tgt_p = core.sample_images(tgt_root, cls, 1, seed + 11)
    if not src_p or not tgt_p:
        st.info("Needs both the synthetic source and real photos.")
        return

    def load(p):
        im = Image.open(p).convert("RGB").resize((160, 160), Image.BILINEAR)
        return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)[None]

    def show(x):
        return Image.fromarray((x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))

    xs, xt = load(src_p[0]), load(tgt_p[0])
    fda = A.fda_transfer(xs, xt, beta=beta) if beta > 0 else xs
    torch.manual_seed(seed)
    both = T.domain_randomize(fda.clone(), dr) if dr > 0 else fda
    cols = st.columns(4)
    for col, img, cap in zip(cols, (xs, xt, fda, both),
                             ("① synthetic render", "② real photo (style donor)", f"③ Fourier DA β={beta:.2f}",
                              f"④ + domain randomisation {dr:.1f}")):
        col.image(show(img), width="stretch")
        col.markdown(f"<div class='imgcap'>{cap}</div>", unsafe_allow_html=True)
    if st.button("🎲 New example", key="lab_new"):
        st.session_state["lab_seed"] = seed + 1
        st.rerun()
