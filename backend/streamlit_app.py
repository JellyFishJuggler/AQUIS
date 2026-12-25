"""AQUIS ML showcase — read-only Streamlit entry point.

Run from this directory with ``python -m streamlit run streamlit_app.py``.
The app presents existing ML data and artifacts; it does not train models,
fetch data, or write generated outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

BACKEND_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_ROOT.parent
APP_PAGES = BACKEND_ROOT / "app_pages"

# `st.navigation` runs each page with `exec(code, module.__dict__)`, which does NOT
# put the page's own directory on `sys.path` the way running a script directly
# would. The pages import their shared helpers by flat name (`_data`,
# `_up_boundary`), so both the repo root (for `backend.serving.core`, `ml.pipelines.model`, ...)
# and app_pages (for those helpers) must be importable before `page.run()`.
# Order matters: app_pages first, so `_data` can never be shadowed.
for _p in (APP_PAGES, REPO_ROOT):
    _s = str(_p)
    if _s in sys.path:
        sys.path.remove(_s)
    sys.path.insert(0, _s)

st.set_page_config(
    page_title="AQUIS — groundwater platform",
    page_icon=":material/water_drop:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("AQUIS")
st.sidebar.caption("Groundwater monitoring & forecasting")


def _p(name: str, title: str, icon: str):
    return st.Page(str(APP_PAGES / name), title=title, icon=icon)


# Trimmed navigation: only the map and the data-source page are exposed.
# The other page modules (monitoring, station, water_balance, quality,
# forecast_explorer, overview, evaluation, feature_explorer) remain on disk and
# can be re-added here; they are simply not routed.
page = st.navigation(
    [
        _p("map_view.py", "Map", ":material/map:"),
        _p("data_quality.py", "Sources & limits", ":material/database:"),
    ],
    position="sidebar",
)
page.run()

