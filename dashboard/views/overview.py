import streamlit as st

import core
import ui
from views.common import real_runs

FLOW = [
    ("01", "Simulate", "Procedural renderer draws unlimited labelled vessels: 5 classes, random geometry, sea "
                       "state, horizon, wake.", "zero", "0 real labels"),
    ("02", "Bridge appearance", "Domain randomisation + Fourier Domain Adaptation repaint renders with the "
                                "colour/texture spectrum of real photos.", "zero", "0 real labels"),
    ("03", "Align features", "CDAN adversarial training + CORAL make synthetic and real features "
                             "indistinguishable.", "zero", "0 real labels"),
    ("04", "Self-train", "A mean-teacher pseudo-labels unlabelled real photos it is confident about, with "
                         "distribution alignment.", "zero", "0 real labels"),
    ("05", "Ask a human", "Active learning picks the few most uncertain and most diverse real photos for "
                          "labelling.", "few", "a few real labels"),
]


def render():
    ui.hero("Sim-to-real transfer · label-efficient learning",
            "Train on a <span>simulator</span>.<br>Recognise <span>real warships</span>.",
            "Computational methods for transferring models trained on synthetic maritime environments to "
            "real-world naval imagery while minimising the need for manually labelled data.",
            ["Domain randomisation", "Fourier DA", "CDAN + CORAL", "Mean-teacher", "Active learning",
             "Grad-CAM", "Real Kaggle ship photos"])

    runs = [r for r in real_runs() if r.startswith("real")]
    ui.section("Headline results", f"from run “{runs[0]}” on real photos" if runs else
               "run the fast demo on the Train page to fill these in")
    h = core.headline(core.load_results(runs[0])) if runs else {}
    c = st.columns(4)
    with c[0]:
        ui.tile("Synthetic only", ui.pct(h.get("source")),
                "accuracy on <b>real</b> photos when trained on renders alone")
    with c[1]:
        gain = (h["zero_label"] - h["source"]) * 100 if {"zero_label", "source"} <= h.keys() else None
        ui.tile("After adaptation · 0 labels", ui.pct(h.get("zero_label")),
                (f'<span class="delta-up">+{gain:.1f} pts</span> without labelling a single real photo'
                 if gain is not None and gain >= 0 else
                 f'<span class="delta-down">{gain:.1f} pts</span> vs synthetic only' if gain is not None
                 else "unsupervised domain adaptation"))
    with c[2]:
        ui.tile("+ active learning", ui.pct(h.get("active")),
                f"with only <b>{h['active_labels']}</b> hand-labelled real photos" if "active_labels" in h
                else "a handful of queried labels")
    with c[3]:
        ui.tile("of fully-supervised accuracy", ui.pct(min(h["oracle_ratio"], 1.0), 0) if "oracle_ratio" in h
                else "–",
                f"using <b>{ui.pct(1 - h['label_saving'], 1)}</b> of the labels "
                f"({h['active_labels']} vs {h['oracle_labels']})" if "label_saving" in h
                else "oracle = every real photo labelled")

    ui.section("How it works", "each stage starts from the previous one's weights")
    st.markdown('<div class="flow">' + "".join(
        f'<div class="step"><div class="n">STAGE {n}</div><h5>{t}</h5><p>{d}</p>'
        f'<span class="lbl {cls}">{lab}</span></div>' for n, t, d, cls, lab in FLOW) + "</div>",
        unsafe_allow_html=True)

    ui.section("Why it matters")
    c = st.columns(3)
    with c[0]:
        ui.card("🛰️ Labels are the bottleneck",
                "Expert annotation of naval imagery is slow, costly and often classified. Simulators are cheap "
                "and unlimited, but models trained on them fail on real photos: the <i>domain gap</i>.")
    with c[1]:
        ui.card("⚓ Real-world use",
                "Maritime domain awareness, port security, illegal-fishing and smuggling detection, search &amp; "
                "rescue: anywhere new vessel types appear faster than labelled data does.")
    with c[2]:
        ui.card("🔍 Trustworthy by design",
                "Calibration (ECE), per-class accuracy and Grad-CAM heat-maps show <i>where</i> the model looks, "
                "so operators can catch shortcuts before deployment.")

    ui.section("Run it in three steps")
    ready = core.dataset_ready("real_lite") and core.dataset_ready("synthetic_gos")
    steps = [("Data", "Download the real ship photos and render the synthetic source.", ready),
             ("Train", "Launch the fast demo and watch every stage live.", bool(runs)),
             ("Explore", "Compare methods, inspect predictions with Grad-CAM, label photos yourself.", bool(runs))]
    c = st.columns(3)
    for col, (i, (t, d, ok)) in zip(c, enumerate(steps, 1)):
        with col:
            badge = ui.pill("good", "done") if ok else ui.pill("warning", "to do")
            ui.card(f"{i}. {t} &nbsp; {badge}", d)
    c = st.columns(3)
    for col, url, text in zip(c, ("data", "train", "results"), ("Open Data →", "Open Train →", "Open Results →")):
        if col.button(text, key=f"go_{url}", width="stretch"):
            st.switch_page(st.session_state["_pages"][url])
