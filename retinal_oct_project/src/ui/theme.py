"""Theme adapter for RetinalVision-Calibrated (shares unified UI design tokens without sys.path conflicts)."""

import html
import importlib.util
from pathlib import Path
from typing import Callable
import streamlit as st


def _load_shared_ui():
    shared_path = Path(__file__).resolve().parents[3] / "pneumonia_xray_project" / "src" / "ui_components.py"
    if not shared_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_clinical_shared_ui", str(shared_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SHARED = _load_shared_ui()


def _fallback_noop(*args, **kwargs):
    return None


if _SHARED is not None:
    inject_clinical_theme = _SHARED.inject_clinical_theme
    render_sidebar_brand = _SHARED.render_sidebar_brand
    render_sidebar_runtime_tiles = _SHARED.render_sidebar_runtime_tiles
    render_hero_header = _SHARED.render_hero_header
    render_capability_cards = _SHARED.render_capability_cards
    render_telemetry_bar = _SHARED.render_telemetry_bar
    render_verdict_banner = _SHARED.render_verdict_banner
    render_reference_rows = _SHARED.render_reference_rows
    render_workflow_steps = _SHARED.render_workflow_steps
    render_clinical_footer = _SHARED.render_clinical_footer
else:
    inject_clinical_theme: Callable = _fallback_noop
    render_sidebar_brand: Callable = _fallback_noop
    render_sidebar_runtime_tiles: Callable = _fallback_noop
    render_telemetry_bar: Callable = _fallback_noop
    render_capability_cards: Callable = _fallback_noop
    render_reference_rows: Callable = _fallback_noop
    render_workflow_steps: Callable = _fallback_noop

    def render_hero_header(eyebrow: str, title_text: str, subtitle: str, pills: list[str]) -> None:
        st.caption(eyebrow)
        st.title(title_text)
        st.markdown(f"**{subtitle}**")

    def render_verdict_banner(
        badge_text: str,
        accent_color: str,
        summary: str,
        care_label: str,
        care_value: str,
        action_label: str,
        action_value: str,
    ) -> None:
        color = html.escape(str(accent_color))
        st.markdown(
            f'<div style="background:{color};color:#fff;padding:10px 16px;border-radius:8px;font-weight:700;">'
            f"{html.escape(badge_text)}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{html.escape(care_label)}:** {html.escape(care_value)}")
        st.markdown(f"**{html.escape(action_label)}:** {html.escape(action_value)}")

    def render_clinical_footer(disclaimer: str) -> None:
        st.markdown("---")
        st.markdown(f"*{html.escape(disclaimer)}*")
