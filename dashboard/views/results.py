import json

import plotly.graph_objects as go
import streamlit as st

import core
import ui
from views.common import pick_run


def entity(key: str) -> str:
    if key.startswith("source_only"):
        return "source"
    if key.startswith("active_random"):
        return "random"
    if key.startswith("target_fewshot"):
        return "fewshot"
    if key.startswith("source_finetune"):
        return "finetune"
    if key == "target_oracle":
        return "oracle"
    return "ours"


LEGEND = {"source": "Synthetic only", "ours": "Ours", "random": "Random queries", "fewshot": "Real labels only",
          "finetune": "Fine-tune", "oracle": "Oracle"}


def render():
    ui.page_header("Results", "Every number is measured on <b>held-out real photos</b> the model never trained on.")
    run = pick_run("res_run")
    if not run:
        st.info("No finished runs yet. Start one on the Train page.")
        return
    res = core.load_results(run)
    rows = core.method_rows(res)
    if not rows:
        st.info("This run has not recorded any results yet.")
        return
    is_real = not res["config"]["data"]["target_test"].startswith(("data/quick", "data/synthetic"))
    if not is_real:
        st.warning("This run's target is the synthetic *real-proxy*, not real photos. Treat the numbers as a "
                   "pipeline check only.")

    h = core.headline(res)
    c = st.columns(4)
    with c[0]:
        ui.tile("Synthetic only", ui.pct(h.get("source")), "no adaptation, no real labels")
    with c[1]:
        g = (h["zero_label"] - h["source"]) * 100 if {"zero_label", "source"} <= h.keys() else 0
        ui.tile("Best with 0 real labels", ui.pct(h.get("zero_label")),
                f"<span class='{'delta-up' if g >= 0 else 'delta-down'}'>{g:+.1f} pts</span> from adaptation alone")
    with c[2]:
        ui.tile("+ active learning", ui.pct(h.get("active")),
                f"<b>{h.get('active_labels', 0)}</b> labelled real photos")
    with c[3]:
        ui.tile("Fully supervised (oracle)", ui.pct(h.get("oracle")),
                (f"needs <b>{h['oracle_labels']:,}</b> labels · we reach <b>{ui.pct(h['oracle_ratio'], 0)}</b> of it"
                 if h["oracle_ratio"] <= 1 else f"needs <b>{h['oracle_labels']:,}</b> labels · we <b>beat</b> it")
                if "oracle_ratio" in h else "upper bound")

    metric = st.segmented_control("Metric", ["Accuracy", "Macro-F1"], default="Accuracy", key="res_metric")
    mk = "macro_f1" if metric == "Macro-F1" else "acc"

    # ---------------------------------------------------------------- ablation
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        ui.section("What each component adds", "progressive ablation, top to bottom")
        fig = go.Figure()
        order = [r for r in rows if r["group"] == "zero"] + \
                [r for r in rows if r["group"] == "active" and r["key"].endswith(f"_{h.get('active_labels')}lbl")] + \
                [r for r in rows if r["group"] in ("baseline", "oracle")]
        seen = set()
        for r in order:
            e = entity(r["key"])
            fig.add_bar(y=[r["label"]], x=[r[mk] * 100], orientation="h", name=LEGEND[e], legendgroup=e,
                        showlegend=e not in seen, marker=dict(color=ui.C[e], line=dict(color=ui.SURFACE, width=2),
                                                             cornerradius=4),
                        customdata=[[r["n_target_labels"], r["ece"], r.get("note", "")]],
                        hovertemplate="<b>%{y}</b><br>" + metric + ": %{x:.1f}%<br>real labels: %{customdata[0]}"
                                      "<br>ECE: %{customdata[1]:.3f}<br>%{customdata[2]}<extra></extra>")
            seen.add(e)
        best = max(order, key=lambda r: r[mk] if r["group"] != "oracle" else -1)
        fig.add_annotation(y=best["label"], x=best[mk] * 100, text=f"  {best[mk] * 100:.1f}%", showarrow=False,
                           xanchor="left", font=dict(color=ui.INK, size=12))
        fig.update_yaxes(categoryorder="array", categoryarray=[r["label"] for r in order][::-1])
        fig.update_xaxes(range=[0, 100], title=f"{metric} on real test photos (%)")
        ui.chart(ui.fig_layout(fig, height=max(320, 34 * len(order) + 90)))

    # --------------------------------------------------------- label efficiency
    with right:
        ui.section("Label efficiency", "accuracy vs. number of hand-labelled real photos")
        fig = go.Figure()
        curve = res.get("label_curve", [])
        for strat in sorted({p["strategy"] for p in curve}, key=lambda s: s != "hybrid"):
            pts = [p for p in curve if p["strategy"] == strat]
            e = "random" if strat == "random" else "ours"
            name = "Ours · UDA + random queries" if strat == "random" else f"Ours · UDA + {strat} active learning"
            fig.add_scatter(x=[p["n_labels"] for p in pts], y=[p[mk] * 100 for p in pts], mode="lines+markers",
                            name=name, line=dict(color=ui.C[e], width=2),
                            marker=dict(size=9, color=ui.C[e], line=dict(color=ui.SURFACE, width=2)),
                            hovertemplate="%{x} labels → %{y:.1f}%<extra>" + name + "</extra>")
        for r in rows:
            if r["group"] == "baseline":
                e = entity(r["key"])
                fig.add_scatter(x=[r["n_target_labels"]], y=[r[mk] * 100], mode="markers", name=LEGEND[e],
                                marker=dict(size=12, symbol="x", color=ui.C[e], line=dict(width=0)),
                                hovertemplate="%{x} labels → %{y:.1f}%<extra>" + LEGEND[e] + "</extra>")
        orc = next((r for r in rows if r["group"] == "oracle"), None)
        if orc:
            fig.add_hline(y=orc[mk] * 100, line=dict(color=ui.C["oracle"], dash="dash", width=1.5),
                          annotation_text=f"oracle · {orc['n_target_labels']:,} labels · {orc[mk] * 100:.1f}%",
                          annotation_font_color=ui.INK2, annotation_position="bottom right")
        fig.update_xaxes(title="hand-labelled real photos", rangemode="tozero")
        fig.update_yaxes(title=f"{metric} (%)", range=[0, 100])
        ui.chart(ui.fig_layout(fig, height=420, hovermode="closest"))

    # ------------------------------------------------------------ per class
    left, right = st.columns(2, gap="large")
    choices = [r["key"] for r in rows]
    best_key = max((r for r in rows if r["group"] != "oracle"), key=lambda r: r["acc"])["key"]
    with left:
        ui.section("Per-class accuracy", "synthetic only vs. best adapted model")
        classes = res["config"]["data"]["classes"]
        fig = go.Figure()
        for key, e, name in (("source_only", "source", "Synthetic only"),
                             (best_key, "ours", core.pretty(best_key))):
            if key in res["results"]:
                pc = res["results"][key]["per_class_acc"]
                fig.add_bar(x=classes, y=[pc[c] * 100 for c in classes], name=name,
                            marker=dict(color=ui.C[e], line=dict(color=ui.SURFACE, width=2), cornerradius=4),
                            hovertemplate="%{x}: %{y:.1f}%<extra>" + name + "</extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 100], title="accuracy (%)")
        ui.chart(ui.fig_layout(fig, height=360))
    with right:
        ui.section("Confusion matrix", "rows = true class, columns = predicted")
        sel = st.selectbox("Method", choices, index=choices.index(best_key), format_func=core.pretty,
                           key="cm_method", label_visibility="collapsed")
        cm = res["results"][sel]["confusion"]
        tot = [max(sum(r), 1) for r in cm]
        z = [[v / t * 100 for v in r] for r, t in zip(cm, tot)]
        fig = go.Figure(go.Heatmap(
            z=z, x=classes, y=classes, colorscale=ui.SEQ, zmin=0, zmax=100, xgap=2, ygap=2,
            customdata=cm, text=[[f"{v:.0f}%" for v in r] for r in z], texttemplate="%{text}",
            textfont=dict(color=ui.INK, size=12),
            hovertemplate="true %{y} → predicted %{x}<br>%{customdata} photos (%{z:.1f}% of row)<extra></extra>",
            colorbar=dict(title=dict(text="% of row", font=dict(color=ui.INK2)), tickfont=dict(color=ui.INK2),
                          outlinewidth=0)))
        fig.update_yaxes(autorange="reversed")
        ui.chart(ui.fig_layout(fig, height=330, legend=False))

    # ------------------------------------------------------------ training curves
    info = res["results"].get("_train_info", {})
    if info:
        ui.section("Training dynamics", "loss terms logged during each stage")
        stage = st.selectbox("Stage", list(info), format_func=core.pretty, key="dyn_stage",
                             index=list(info).index("uda_full") if "uda_full" in info else 0)
        hist = info[stage]["history"]
        terms = [k for k in hist[0] if k != "step"] if hist else []
        palette = list(ui.C.values())[:5]
        fig = go.Figure()
        for i, t in enumerate(terms[:5]):
            fig.add_scatter(x=[p["step"] for p in hist], y=[p.get(t) for p in hist], mode="lines+markers", name=t,
                            line=dict(color=palette[i], width=2), marker=dict(size=8),
                            hovertemplate=f"{t}: " + "%{y:.3f} @ step %{x}<extra></extra>")
        fig.update_xaxes(title="step")
        st.caption("src = synthetic CE · dann = domain discriminator · coral = feature covariance gap · st = "
                   "pseudo-label loss · mask = share of real photos confident enough to pseudo-label · pl_acc = "
                   "pseudo-label precision (diagnostic only, never used for training)")
        ui.chart(ui.fig_layout(fig, height=320, hovermode="x unified"))

    # ------------------------------------------------------------ table
    ui.section("All methods")
    st.dataframe([{"method": r["label"], "real labels": r["n_target_labels"], "accuracy %": r["acc"] * 100,
                   "macro-F1 %": r["macro_f1"] * 100, "ECE ↓": r["ece"],
                   "synthetic acc %": r.get("source_acc", float("nan")) * 100, "notes": r.get("note", "")}
                  for r in rows], hide_index=True, width="stretch",
                 column_config={"accuracy %": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                              format="%.1f"),
                                "macro-F1 %": st.column_config.NumberColumn(format="%.1f"),
                                "ECE ↓": st.column_config.NumberColumn(format="%.3f"),
                                "synthetic acc %": st.column_config.NumberColumn(format="%.1f")})
    st.download_button("⬇ results.json", json.dumps(res, indent=2), file_name=f"{run}_results.json",
                       mime="application/json")
