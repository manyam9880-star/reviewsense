"""Reusable visual components (HTML + CSS) and navigation helpers."""

from __future__ import annotations

import base64
import html as html_lib
from functools import lru_cache

import streamlit as st

from core import config

FONT_IMPORTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
    "&family=Space+Grotesk:wght@500;600;700&display=swap');\n"
    "@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:"
    "opsz,wght,FILL,GRAD@20..48,300..600,0..1,0&display=block');\n"
)


# --------------------------------------------------------------------------
# Basics
# --------------------------------------------------------------------------
def clean_html(markup: str) -> str:
    """Remove indentation and blank lines so Markdown never treats HTML as a code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render(markup: str) -> None:
    st.markdown(clean_html(markup), unsafe_allow_html=True)


def esc(value) -> str:
    return html_lib.escape(str(value))


def icon(name: str, extra_class: str = "") -> str:
    return f'<span class="material-symbols-rounded {extra_class}">{name}</span>'


def pct(value, digits: int = 2) -> str:
    return "–" if value is None else f"{value * 100:.{digits}f}%"


def inject_css() -> None:
    css = config.CSS_PATH.read_text(encoding="utf-8") if config.CSS_PATH.exists() else ""
    st.markdown(f"<style>{FONT_IMPORTS}{css}</style>", unsafe_allow_html=True)


@lru_cache(maxsize=1)
def logo_data_uri() -> str | None:
    if not config.LOGO_PATH.exists():
        return None
    encoded = base64.b64encode(config.LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
def go_to(page_key: str) -> None:
    """Button callback: switch page (runs before the next rerun)."""
    st.session_state["page"] = page_key


def nav_button(label: str, target: str, key: str, material_icon: str = "arrow_forward",
               primary: bool = True) -> None:
    st.button(label, key=key, icon=f":material/{material_icon}:", type="primary" if primary else "secondary",
              on_click=go_to, args=(target,), width="stretch")


def sidebar_brand() -> None:
    logo = logo_data_uri()
    logo_html = f'<img src="{logo}" alt="ReviewSense logo">' if logo else icon("neurology", "brand-fallback")
    render(f"""
        <div class="brand">
            {logo_html}
            <div class="brand-name">Review<span>Sense</span></div>
            <div class="brand-tagline">AI-Powered Fake News Detection</div>
        </div>
    """)


def sidebar_footer(status: dict) -> None:
    render(f"""
        <div class="sidebar-footer">
            <div class="status-pill status-{status['level']} small">
                <span class="dot"></span>{esc(status['label'])}
            </div>
            <div class="sidebar-note">Times shown in {esc(config.DISPLAY_TZ_NAME)}</div>
        </div>
    """)


# --------------------------------------------------------------------------
# Layout components
# --------------------------------------------------------------------------
def card(key: str):
    """Glass card container. Use as `with ui.card("name"):`."""
    return st.container(key=f"card_{key}")


def status_pill(status: dict) -> str:
    return (f'<div class="status-pill status-{status["level"]}" title="{esc(status.get("detail") or "")}">'
            f'<span class="dot"></span>{esc(status["label"])}</div>')


def page_header(title: str, highlight: str, subtitle: str, header_icon: str, status: dict | None = None) -> None:
    right = status_pill(status) if status else ""
    render(f"""
        <div class="page-header">
            <div class="page-header-left">
                <div class="page-header-icon">{icon(header_icon)}</div>
                <div>
                    <h1>{esc(title)} <span class="gradient-text">{esc(highlight)}</span></h1>
                    <p>{esc(subtitle)}</p>
                </div>
            </div>
            {right}
        </div>
    """)


def section_title(title: str, title_icon: str, suffix: str = "") -> None:
    suffix_html = f'<span class="section-suffix">{esc(suffix)}</span>' if suffix else ""
    render(f'<div class="section-title">{icon(title_icon)}<span>{esc(title)}</span>{suffix_html}</div>')


def kpi_card(card_icon: str, label: str, value: str, caption: str, accent: str) -> str:
    return f"""
        <div class="kpi-card accent-{accent}">
            <div class="kpi-icon">{icon(card_icon)}</div>
            <div class="kpi-body">
                <div class="kpi-label">{esc(label)}</div>
                <div class="kpi-value">{esc(value)}</div>
                <div class="kpi-caption">{esc(caption)}</div>
            </div>
        </div>
    """


def kpi_grid(cards: list[str]) -> None:
    render(f'<div class="kpi-grid">{"".join(cards)}</div>')


def mini_stat(label: str, value: str, accent: str = "violet", stat_icon: str | None = None) -> str:
    icon_html = icon(stat_icon) if stat_icon else ""
    return (f'<div class="mini-stat accent-{accent}"><div class="mini-label">{icon_html}{esc(label)}</div>'
            f'<div class="mini-value">{esc(value)}</div></div>')


def mini_stat_grid(stats: list[str]) -> None:
    render(f'<div class="mini-grid">{"".join(stats)}</div>')


def badge(label: str) -> str:
    css_class = "badge-real" if label == "REAL" else "badge-fake"
    return f'<span class="badge {css_class}">{esc(label)}</span>'


def chips(items: list[str]) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip">{esc(item)}</span>' for item in items) + "</div>"


def empty_state(state_icon: str, title: str, message: str) -> None:
    render(f"""
        <div class="empty-state">
            <div class="empty-icon">{icon(state_icon)}</div>
            <div class="empty-title">{esc(title)}</div>
            <div class="empty-text">{esc(message)}</div>
        </div>
    """)


def note(message: str, kind: str = "info", note_icon: str = "info") -> None:
    """Small coloured callout. kind: info | warning | danger | success."""
    render(f'<div class="note note-{kind}">{icon(note_icon)}<div>{message}</div></div>')


def disclaimer() -> None:
    note("ReviewSense gives a <b>model-based classification</b> of the writing style and vocabulary, learned "
         "from the ISOT dataset. It does <b>not</b> verify facts. Always confirm important news with "
         "trusted, independent sources.", kind="warning", note_icon="gavel")


def image_card(path, caption: str) -> None:
    if path is None:
        note(f"Image not found in the artifacts: {esc(caption)}", kind="warning", note_icon="image_not_supported")
        return
    st.image(str(path), caption=caption)


def artifact_error(missing: list[str]) -> None:
    note("Some backend artifacts are missing: <b>" + esc(", ".join(missing)) + "</b>. Make sure "
         "<code>ReviewSense_Artifacts/</code> was extracted next to <code>app.py</code> without renaming "
         "any folder.", kind="danger", note_icon="error")
