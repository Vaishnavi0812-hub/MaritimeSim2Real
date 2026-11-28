import time

import streamlit as st
from PIL import Image

import core
import ui
from views.common import model_for


def _human_runs():
    if not core.RUNS.is_dir():
        return []
    return [d.name for d in sorted(core.RUNS.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True)
            if d.is_dir() and (d / "annotations").is_dir()]


def _resume(run: str):
    job = core.job_info("train")
    if job and job.get("experiment") == run:
        path, preset = job["config"], job.get("preset", "real_human")
    else:
        cfg = core.load_config(core.PRESETS["real_human"]["config"])
        cfg["experiment"] = run
        path, preset = core.write_job_config(cfg), "real_human"
    core.start_job("train", ["scripts/run_pipeline.py", "--config", path],
                   {"preset": preset, "config": path, "experiment": run})


def render():
    ui.page_header("Label", "Active learning picks the real photos that would teach the model the most. "
                            "You label only those.")
    runs = _human_runs()
    job = core.job_info("train")
    if not runs:
        st.markdown("<div class='card'><h4>No labelling session yet</h4><p>Start the experiment "
                    "<b>Real ships · You are the annotator</b> on the Train page. After the unsupervised stages "
                    "(~10 min on CPU) the model asks you for 12 labels per round, right here.</p></div>",
                    unsafe_allow_html=True)
        ok, _ = core.preset_ready("real_human")
        if st.button("🚀 Start a labelling session", type="primary", disabled=not ok or bool(job and job["running"])):
            cfg = core.load_config(core.PRESETS["real_human"]["config"])
            path = core.write_job_config(cfg)
            core.start_job("train", ["scripts/run_pipeline.py", "--config", path],
                           {"preset": "real_human", "config": path, "experiment": cfg["experiment"]})
            st.switch_page(st.session_state["_pages"]["train"])
        return

    run = st.selectbox("Session", runs, key="lab_run")
    hist = core.annotation_history(run)
    done = [h for h in hist if h["labelled"] == h["queried"]]
    if done:
        n = sum(h["labelled"] for h in done)
        agree = sum(h["agree"] for h in done)
        c = st.columns(3)
        with c[0]:
            ui.tile("Rounds completed", str(len(done)), f"<b>{n}</b> photos labelled by you")
        with c[1]:
            ui.tile("Agreement with dataset labels", ui.pct(agree / max(n, 1), 0),
                    "how often your label matched the Kaggle ground truth")
        with c[2]:
            r = core.load_results(run) if (core.RUNS / run / "results.json").exists() else None
            acts = [v for k, v in (r or {}).get("results", {}).items() if k.startswith("active_")]
            ui.tile("Model accuracy now", ui.pct(acts[-1]["acc"]) if acts else "–",
                    "on held-out real test photos")

    path, rows = core.pending_queries(run)
    if not path:
        running = bool(job and job["running"] and job.get("experiment") == run)
        if running:
            st.info("Training is running. New photos to label will appear here when the next round starts.")
        else:
            st.success("Nothing waiting for labels. All rounds done, or the next round hasn't started yet.")
        return

    rnd = int(path.stem.replace("queries_round", ""))
    ui.section(f"Round {rnd} · {len(rows)} photos", "chosen for being uncertain and different from what the "
                                                     "model already knows")
    # suggestions from the most recent model of this session
    ck = core.checkpoint_choices(run)
    sugg_name = next((n for n in ck if n.startswith("Adapted + active")), None) or \
        next((n for n in ck if n.startswith("Adapted")), None)
    model = cfg = None
    if sugg_name:
        model, cfg = model_for(run, ck[sugg_name])
    prefill = st.toggle("Pre-fill with the model's guesses", value=False,
                        help="Faster, but you might anchor on the model's mistakes.")
    classes = core.CLASSES
    labels = {}
    for start in range(0, len(rows), 4):
        cols = st.columns(4)
        for col, r in zip(cols, rows[start:start + 4]):
            with col, st.container(border=True):
                img = Image.open(r["path"]).convert("RGB")
                st.image(img.resize((240, 240)), width="stretch")
                guess = None
                if model is not None:
                    probs, _ = core.classify(model, img, cfg["data"].get("img_size", 64), with_cam=False)
                    guess = classes[int(probs.argmax())]
                    st.markdown(f"<div class='imgcap'>model guess: <b>{guess}</b> · {probs.max() * 100:.0f}%</div>",
                                unsafe_allow_html=True)
                default = r["label"].strip() or (guess if prefill else None)
                labels[r["index"]] = st.pills("class", classes, default=default, key=f"lbl_{run}_{rnd}_{r['index']}",
                                              label_visibility="collapsed",
                                              format_func=lambda c: f"{core.CLASS_ICON[c]} {c}") or ""
    n_done = sum(bool(v) for v in labels.values())
    st.progress(n_done / len(rows), text=f"{n_done}/{len(rows)} labelled")
    c = st.columns([1, 1, 2])
    if c[0].button("💾 Save progress", width="stretch"):
        core.save_labels(path, rows, labels)
        st.toast("Saved")
    if c[1].button("✅ Submit & continue training", type="primary", width="stretch",
                   disabled=n_done < len(rows) or bool(job and job["running"])):
        core.save_labels(path, rows, labels)
        _resume(run)
        time.sleep(0.5)
        st.switch_page(st.session_state["_pages"]["train"])
    with st.expander("Class guide"):
        for k in classes:
            st.markdown(f"- {core.CLASS_ICON[k]} **{k}**: {core.CLASS_NOTE[k]}")
