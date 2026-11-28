"""Helpers shared by several pages."""
from __future__ import annotations

from typing import Optional

import streamlit as st

import core


def real_runs():
    """Runs on real photos first, then the rest."""
    runs = core.list_runs()
    return sorted(runs, key=lambda r: (not r.startswith("real"), runs.index(r)))


def pick_run(key: str, label: str = "Experiment run") -> Optional[str]:
    runs = real_runs()
    if not runs:
        return None
    return st.selectbox(label, runs, key=key,
                        format_func=lambda r: f"{r}  ·  real photos" if r.startswith("real") else f"{r}  ·  synthetic")


@st.cache_resource(show_spinner="Loading model…", max_entries=8)
def cached_model(run: str, ckpt: str, mtime: float):
    res = core.load_results(run)
    return core.load_model(res["config"], ckpt), res["config"]


def model_for(run: str, ckpt: str):
    import os
    return cached_model(run, ckpt, os.path.getmtime(ckpt))
