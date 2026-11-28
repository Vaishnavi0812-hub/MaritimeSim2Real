import csv
import io
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import core
import ui
from views.common import model_for, pick_run


def _probs_fig(probs, classes, color):
    order = sorted(range(len(classes)), key=lambda i: probs[i])
    top = max(range(len(classes)), key=lambda i: probs[i])
    fig = go.Figure(go.Bar(
        y=[classes[i] for i in order], x=[probs[i] * 100 for i in order], orientation="h",
        marker=dict(color=[color if i == top else "#2a3a58" for i in order], cornerradius=4,
                    line=dict(color=ui.SURFACE, width=2)),
        text=[f"{probs[i] * 100:.0f}%" if i == top else "" for i in order], textposition="outside",
        textfont=dict(color=ui.INK), hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 115], showticklabels=False, showgrid=False)
    return ui.fig_layout(fig, height=190, legend=False)


def render():
    ui.page_header("Inspect", "Classify any ship photo and see <b>where</b> the model looks (Grad-CAM). "
                              "Compare the synthetic-only model with the adapted one.")
    run = pick_run("insp_run")
    if not run:
        st.info("Train a model first (Train page).")
        return
    choices = core.checkpoint_choices(run)
    if not choices:
        st.info("This run has no checkpoints yet.")
        return
    res = core.load_results(run)
    cfg = res["config"]
    classes, size = cfg["data"]["classes"], cfg["data"].get("img_size", 64)

    c = st.columns([1.3, 1, 1])
    names = list(choices)
    best = core.best_checkpoint_name(choices)
    model_name = c[0].selectbox("Model", names, index=names.index(best))
    compare = c[1].toggle("Compare with synthetic-only", value="Synthetic only (no adaptation)" in choices
                          and model_name != "Synthetic only (no adaptation)")
    show_cam = c[2].toggle("Grad-CAM heat-map", value=True)

    src = st.segmented_control("Images", ["Upload photos", "Random real test photos"],
                               default="Random real test photos", key="insp_src")
    items = []  # (name, PIL, true label or None)
    if src == "Upload photos":
        ups = st.file_uploader("Ship photos", type=["jpg", "jpeg", "png", "webp", "bmp"],
                               accept_multiple_files=True, label_visibility="collapsed")
        items = [(u.name, Image.open(u).convert("RGB"), None) for u in ups or []]
    else:
        root = cfg["data"]["target_test"]
        seed = st.session_state.get("insp_seed", 0)
        n = st.slider("How many", 1, 12, 4, key="insp_n")
        per = [p for cls in classes for p in core.sample_images(root, cls, n, seed + 31 * classes.index(cls))]
        import random
        rnd = random.Random(seed)
        rnd.shuffle(per)
        items = [(Path(p).name, Image.open(p).convert("RGB"), Path(p).parent.name) for p in per[:n]]
        if st.button("🎲 New photos"):
            st.session_state["insp_seed"] = seed + 1
            st.rerun()
    if not items:
        st.info("Upload one or more photos to classify.")
        return

    model, _ = model_for(run, choices[model_name])
    base = model_for(run, choices["Synthetic only (no adaptation)"])[0] if compare else None

    out_rows = []
    for name, img, truth in items:
        probs, cam = core.classify(model, img, size, with_cam=show_cam)
        pred = classes[int(probs.argmax())]
        out_rows.append({"image": name, "prediction": pred, "confidence": float(probs.max()),
                         **({"true": truth} if truth else {}), **{c: float(p) for c, p in zip(classes, probs)}})
        with st.container(border=True):
            cols = st.columns([1, 1, 1.4] + ([1.4] if compare else []))
            cols[0].image(img.resize((260, 260)), width="stretch")
            cols[0].markdown(f"<div class='imgcap'>{ui.esc(name)}" + (f" · true: <b>{truth}</b>" if truth else "")
                             + "</div>", unsafe_allow_html=True)
            if cam is not None:
                cols[1].image(core.cam_overlay(img, cam), width="stretch")
                cols[1].markdown("<div class='imgcap'>Grad-CAM: bright = drives the decision</div>",
                                 unsafe_allow_html=True)
            ok = truth is None or truth == pred
            verdict = "" if truth is None else (ui.pill("good", "correct") if ok else ui.pill("critical", "wrong"))
            with cols[2]:
                st.markdown(f"**{core.CLASS_ICON.get(pred, '')} {pred.title()}** · {probs.max() * 100:.0f}% "
                            f"&nbsp;{verdict}<br><span class='muted' style='font-size:.8rem'>{model_name}</span>",
                            unsafe_allow_html=True)
                st.plotly_chart(_probs_fig(probs, classes, ui.C["ours"]), width="stretch", theme=None,
                                config=ui.PLOTLY_CFG, key=f"p_{name}_{id(img)}")
            if compare:
                bp, _ = core.classify(base, img, size, with_cam=False)
                bpred = classes[int(bp.argmax())]
                bver = "" if truth is None else (ui.pill("good", "correct") if bpred == truth
                                                 else ui.pill("critical", "wrong"))
                with cols[3]:
                    st.markdown(f"**{core.CLASS_ICON.get(bpred, '')} {bpred.title()}** · {bp.max() * 100:.0f}% "
                                f"&nbsp;{bver}<br><span class='muted' style='font-size:.8rem'>Synthetic only"
                                f"</span>", unsafe_allow_html=True)
                    st.plotly_chart(_probs_fig(bp, classes, ui.C["source"]), width="stretch", theme=None,
                                    config=ui.PLOTLY_CFG, key=f"b_{name}_{id(img)}")

    if out_rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
        st.download_button("⬇ predictions.csv", buf.getvalue(), file_name="predictions.csv", mime="text/csv")
