"""ReviewSense – AI-Powered Fake News Detection (Streamlit frontend).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from core import config

st.set_page_config(
    page_title="ReviewSense – AI Fake News Detection",
    page_icon=str(config.LOGO_PATH) if config.LOGO_PATH.exists() else ":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core import database, services, ui  # noqa: E402  (must come after set_page_config)
from views import (  # noqa: E402
    about,
    analyzer,
    dataset_explorer,
    history,
    how_it_works,
    model_intelligence,
    overview,
)

PAGE_RENDERERS = {
    "overview": overview.render,
    "analyzer": analyzer.render,
    "models": model_intelligence.render,
    "history": history.render,
    "dataset": dataset_explorer.render,
    "how": how_it_works.render,
    "about": about.render,
}


def main() -> None:
    ui.inject_css()

    try:
        database.init_db()
    except Exception as error:  # noqa: BLE001
        ui.note(f"Could not open the history database at <code>{ui.esc(config.DB_PATH)}</code>: "
                f"{ui.esc(error)}", kind="danger", note_icon="error")
        st.stop()

    if st.session_state.get("page") not in PAGE_RENDERERS:
        st.session_state["page"] = "overview"

    # Load the tokenizer and all four models once per server process (cached).
    services.load_backend_resources()
    status = services.system_status()

    with st.sidebar:
        ui.sidebar_brand()
        for key, label, material_icon in config.PAGES:
            st.button(
                label,
                key=f"nav_{key}",
                icon=f":material/{material_icon}:",
                type="primary" if st.session_state["page"] == key else "secondary",
                on_click=ui.go_to,
                args=(key,),
                width="stretch",
            )
        ui.sidebar_footer(status)

    PAGE_RENDERERS[st.session_state["page"]]()


main()
