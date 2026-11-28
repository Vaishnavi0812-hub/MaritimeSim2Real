"""Headless smoke test: the app shell and every dashboard page render without raising."""
import os

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

DASH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
PAGES = ["overview", "data", "train", "results", "inspector", "label"]

SCRIPT = """
import sys
sys.path.insert(0, {dash!r})
import streamlit as st
import core, ui
from views import {page}
ui.setup()
st.session_state["_pages"] = {{}}
{page}.render()
"""


def test_app_shell():
    at = st_testing.AppTest.from_file(os.path.join(DASH, "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = st_testing.AppTest.from_string(SCRIPT.format(dash=DASH, page=page), default_timeout=180)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
