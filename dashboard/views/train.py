import re
import shutil
import time

import streamlit as st

import core
import ui

_RESULT = re.compile(r"^==> (?P<k>\S+)\s+labels=(?P<n>\d+)\s+acc=\s*(?P<acc>[\d.]+)%\s+macroF1=\s*(?P<f1>[\d.]+)")


def render():
    ui.page_header("Train", "Launch the full sim-to-real pipeline in the background and follow it live. "
                            "Closing the browser does not stop it.")
    job = core.job_info("train")
    running = bool(job and job["running"])

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        ui.section("1 · Choose an experiment")
        names = list(core.PRESETS)
        default = names.index(job["preset"]) if job and job.get("preset") in names else 0
        preset = st.radio("Experiment", names, index=default, label_visibility="collapsed", disabled=running,
                          format_func=lambda n: f"{core.PRESETS[n]['label']}  ·  {core.PRESETS[n]['eta']}")
        p = core.PRESETS[preset]
        ok, missing = core.preset_ready(preset)
        st.markdown(f"<div class='card'><p>{p['desc']}</p><p style='margin-top:8px'><span class='mono'>"
                    f"{p['config']}</span></p></div>", unsafe_allow_html=True)
        if not ok:
            st.warning("Missing data: " + ", ".join(core.DATASETS[m][0] for m in missing)
                       + ". Prepare it on the Data page first.")

        cfg = core.load_config(p["config"])
        with st.expander("Advanced settings", expanded=False):
            a = cfg.setdefault("active", {})
            c1, c2 = st.columns(2)
            seed = c1.number_input("Random seed", 0, 99, int(cfg.get("seed", 0)), disabled=running)
            strat = c2.selectbox("Active-learning strategy", ["hybrid", "entropy", "margin", "kcenter", "random"],
                                 index=["hybrid", "entropy", "margin", "kcenter", "random"].index(
                                     a.get("strategy", "hybrid")), disabled=running,
                                 help="hybrid = uncertainty pre-filter + k-center diversity")
            rounds = c1.number_input("Labelling rounds", 1, 8, int(a.get("rounds", 3)), disabled=running)
            budget = c2.number_input("Labels per round", 1, 200, int(a.get("budget_per_round", 10)),
                                     disabled=running)
            scale = st.select_slider("Training length", [0.25, 0.5, 1.0, 1.5, 2.0], value=1.0,
                                     format_func=lambda v: f"{v:g}×", disabled=running,
                                     help="Multiplies every stage's step count. Longer = more accurate, slower.")
            fresh = st.checkbox("Start fresh (discard this experiment's saved checkpoints)", value=False,
                                disabled=running or preset == "real_human")
        changed = (seed != cfg.get("seed", 0) or strat != a.get("strategy", "hybrid") or
                   rounds != a.get("rounds", 3) or budget != a.get("budget_per_round", 10) or scale != 1.0)
        cfg["seed"], a["strategy"], a["rounds"], a["budget_per_round"] = int(seed), strat, int(rounds), int(budget)
        if strat == "random":
            a["compare_random"] = False
        for st_cfg in cfg["stages"].values():
            st_cfg["steps"] = max(5, int(round(st_cfg["steps"] * scale)))
        if changed:
            cfg["experiment"] = f"{cfg['experiment']}_s{seed}_{strat}_{rounds}x{budget}" + \
                                (f"_{scale:g}x" if scale != 1.0 else "")

        ui.section("2 · Launch")
        b1, b2 = st.columns(2)
        if b1.button("🚀 Start training", type="primary", disabled=running or not ok, width="stretch"):
            run_dir = core.RUNS / cfg["experiment"]
            if fresh and run_dir.exists():
                shutil.rmtree(run_dir)
            path = core.write_job_config(cfg)
            core.start_job("train", ["scripts/run_pipeline.py", "--config", path],
                           {"preset": preset, "config": path, "experiment": cfg["experiment"]})
            time.sleep(0.5)
            st.rerun()
        if b2.button("■ Stop", disabled=not running, width="stretch"):
            core.stop_job("train")
            time.sleep(0.5)
            st.rerun()
        st.caption(f"Run folder: runs/{cfg['experiment']}. Finished stages are checkpointed; restarting resumes "
                   "where it stopped.")
    with right:
        _monitor()


@st.fragment(run_every=2)
def _monitor():
    job = core.job_info("train")
    ui.section("3 · Live monitor")
    if not job:
        st.markdown("<div class='card'><h4>Nothing running yet</h4><p>Pick an experiment and press "
                    "<b>Start training</b>. Each stage appears here as it trains: the synthetic baseline, "
                    "appearance bridging, feature alignment, self-training, then active-learning rounds and the "
                    "label-efficiency baselines.</p></div>", unsafe_allow_html=True)
        return
    cfg = core.load_config(job["config"])
    log = core.read_log(job["log"])
    pr = core.progress(cfg, log, job["running"])
    kind = {"running": ("info", "training"), "finished": ("good", "finished"),
            "waiting_labels": ("warning", "waiting for your labels"), "error": ("critical", "crashed: see log"),
            "stopped": ("serious", "stopped")}[pr["status"]]
    elapsed = time.time() - job["started"]
    eta = ""
    if pr["status"] == "running" and pr["frac"] > 0.02:
        rem = elapsed * (1 - pr["frac"]) / pr["frac"]
        eta = f" · ~{rem / 60:.0f} min left"
    st.markdown(f"{ui.pill(*kind)} &nbsp; <span class='muted'>{job.get('experiment', '')} · "
                f"{elapsed / 60:.1f} min elapsed{eta}</span>", unsafe_allow_html=True)
    st.progress(min(pr["frac"], 1.0), text=f"{pr['frac'] * 100:.0f}% of training steps")
    if pr["status"] == "waiting_labels":
        st.info("Active learning picked the photos it wants labelled. Open the **Label** page, label them, "
                "and training continues automatically.")
        if st.button("Open Label page →"):
            st.switch_page(st.session_state["_pages"]["label"])

    rows = []
    for s in pr["stages"]:
        icon = "✓" if s["state"] == "done" else "•"
        meta = ("from checkpoint" if s["loaded"] else f"{s['step']}/{s['steps']} steps" if s["state"] != "pending"
                else f"{s['steps']} steps")
        rows.append(f"<div class='stage {s['state']}'><div class='dot'>{icon}</div><div class='t'>{s['title']}"
                    f"</div><div class='m'>{meta}</div></div>")
    st.markdown("<div class='card' style='padding:8px 8px;max-height:420px;overflow:auto'>" + "".join(rows)
                + "</div>", unsafe_allow_html=True)

    results = [m.groupdict() for m in map(_RESULT.match, log.splitlines()) if m]
    if results:
        st.markdown("**Live leaderboard** · accuracy on held-out real test photos")
        st.dataframe([{"method": core.pretty(r["k"]), "real labels": int(r["n"]), "accuracy %": float(r["acc"]),
                       "macro-F1 %": float(r["f1"])} for r in results], hide_index=True, width="stretch",
                     column_config={"accuracy %": st.column_config.ProgressColumn(
                         "accuracy %", min_value=0, max_value=100, format="%.1f")})
    with st.expander("Raw log", expanded=pr["status"] == "error"):
        st.code(core.read_log(job["log"], tail=40) or "starting…", language=None)
    if pr["status"] == "finished":
        if st.button("📊 See full results →", type="primary"):
            st.switch_page(st.session_state["_pages"]["results"])
