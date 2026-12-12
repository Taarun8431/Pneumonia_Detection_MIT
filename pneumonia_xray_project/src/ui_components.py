"""Greyish-black PACS clinical UI CSS theme and modular HTML components for CXR & OCT workstations."""

import html
from typing import Dict, Iterable, List, Tuple
import streamlit as st


CLINICAL_CSS = """
<style>
    :root {
        --cli-accent: #3B82F6;
        --cli-accent-soft: #60A5FA;
        --cli-canvas: #14171D;
        --cli-sidebar: #181C24;
        --cli-surface: #1D222B;
        --cli-surface-alt: #232934;
        --cli-border: #2E3644;
        --cli-ink: #E5E7EB;
        --cli-ink-strong: #F3F4F6;
        --cli-muted: #9CA3AF;
    }

    html,
    body,
    .stApp,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    section[data-testid="stMain"] {
        background: linear-gradient(170deg, #12151A 0%, #161A21 55%, #13161C 100%) !important;
        background-color: var(--cli-canvas) !important;
        color: var(--cli-ink) !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(18, 21, 26, 0.86) !important;
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(46, 54, 68, 0.7);
    }

    [data-testid="stHeader"] button,
    [data-testid="stHeader"] svg {
        color: var(--cli-ink) !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .block-container {
        padding-top: 3.35rem !important;
        padding-bottom: 2.2rem;
        max-width: 1420px;
    }

    /* Ensure markdown text & headings stay crisp on greyish-black canvas */
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stMarkdownContainer"] h5 {
        color: var(--cli-ink) !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--cli-muted) !important;
    }

    /* Sidebar greyish-black surface */
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"] {
        background-color: var(--cli-sidebar) !important;
        border-right: 1px solid var(--cli-border);
        color: var(--cli-ink) !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.6rem;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: var(--cli-ink) !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background: #202530;
        border: 1px solid #303846;
        border-radius: 10px;
        padding: 8px 10px;
        margin-bottom: 4px;
        transition: all 0.15s ease;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #262C3A;
        border-color: #4B5A72;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: #263042;
        border-color: var(--cli-accent);
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.18);
    }

    [data-testid="stSidebar"] details,
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: var(--cli-surface-alt) !important;
        border-color: var(--cli-border) !important;
        color: var(--cli-ink) !important;
    }

    /* Main Title */
    [data-testid="stHeadingWithActionElements"] h1 {
        font-size: 1.82rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em !important;
        color: var(--cli-ink-strong) !important;
        margin-top: 0.1rem !important;
        margin-bottom: 0.25rem !important;
        line-height: 1.2 !important;
    }

    [data-testid="stHeadingWithActionElements"] a {
        display: none !important;
    }

    /* Elevated Charcoal Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--cli-surface) !important;
        border: 1px solid var(--cli-border) !important;
        border-radius: 14px !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    }

    /* Metric KPI Cards */
    [data-testid="stMetric"] {
        background-color: var(--cli-surface-alt) !important;
        border: 1px solid #323B4B;
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.7rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.025em;
        color: var(--cli-muted) !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 800 !important;
        color: var(--cli-ink-strong) !important;
    }

    /* Dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(180deg, #1E242F 0%, #191E28 100%) !important;
        border: 2px dashed #475872 !important;
        border-radius: 12px;
        padding: 1rem 0.95rem;
        color: var(--cli-ink) !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }

    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] svg {
        color: #CBD5E1 !important;
        fill: #CBD5E1 !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--cli-accent-soft) !important;
        background: #232A37 !important;
    }

    /* Pill Tabs */
    [data-baseweb="tab-list"] {
        background-color: #161A22;
        padding: 4px;
        border-radius: 10px;
        gap: 4px;
        border: 1px solid #28303E;
    }

    [data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 0.45rem 0.85rem !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        color: var(--cli-muted) !important;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        background-color: #262E3D !important;
        color: #F3F4F6 !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
    }

    /* PACS Obsidian Matte Framing for Medical Imaging Viewports */
    [data-testid="stImage"] {
        background: #0D1016;
        padding: 10px;
        border-radius: 12px;
        border: 1px solid #2B3444;
        box-shadow: inset 0 1px 6px rgba(0, 0, 0, 0.45);
    }

    [data-testid="stImageCaption"] {
        color: #CBD5E1 !important;
        font-size: 0.8rem !important;
        margin-top: 6px !important;
    }

    /* Buttons */
    .stDownloadButton button,
    .stButton button,
    [data-testid="stBaseButton-secondary"] {
        background-color: #242B38 !important;
        border: 1px solid #364154 !important;
        color: #E5E7EB !important;
        border-radius: 10px !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        transition: transform 0.12s ease, background-color 0.15s ease, border-color 0.15s ease;
    }

    .stDownloadButton button:hover,
    .stButton button:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #2C3546 !important;
        border-color: var(--cli-accent-soft) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }

    /* Sidebar Brand */
    .cli-sidebar-brand {
        background: linear-gradient(135deg, #1E324C 0%, #152132 100%);
        color: #F3F4F6;
        border: 1px solid #2E486B;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 6px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
    }

    .cli-sidebar-brand-title {
        font-size: 0.98rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: #F8FAFC;
    }

    .cli-sidebar-brand-sub {
        font-size: 0.75rem;
        color: #BFDBFE;
        margin-top: 2px;
    }

    /* Hero Banner */
    .cli-eyebrow {
        display: inline-flex;
        align-items: center;
        background: #1D2A3F;
        color: #93C5FD;
        border: 1px solid #2E4466;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .cli-subtitle {
        color: #B4BCC8;
        font-size: 0.96rem;
        margin: 0 0 10px 0;
        line-height: 1.5;
    }

    .cli-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 12px;
    }

    .cli-pill {
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        color: #D1D5DB;
        border-radius: 999px;
        padding: 4px 11px;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* 2x2 or 4-col Capability Grids */
    .cli-kpi-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 12px;
    }

    .cli-kpi-grid.cols-4 {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }

    @media (max-width: 960px) {
        .cli-kpi-grid.cols-4 {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 600px) {
        .cli-kpi-grid, .cli-kpi-grid.cols-4 {
            grid-template-columns: 1fr;
        }
    }

    .cli-kpi {
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        border-left: 4px solid var(--accent, #3B82F6);
        border-radius: 10px;
        padding: 11px 13px;
    }

    .cli-kpi-label {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
        margin-bottom: 3px;
    }

    .cli-kpi-val {
        font-size: 1.12rem;
        font-weight: 800;
        color: #F3F4F6;
        margin-bottom: 2px;
    }

    .cli-kpi-desc {
        font-size: 0.78rem;
        color: #B4BCC8;
        line-height: 1.38;
    }

    /* Sidebar Runtime Tiles */
    .cli-status-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin: 4px 0 8px 0;
    }

    .cli-status-tile {
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        border-radius: 10px;
        padding: 7px 10px;
    }

    .cli-status-k {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
        font-weight: 700;
    }

    .cli-status-v {
        font-size: 0.84rem;
        font-weight: 700;
        color: #F3F4F6;
        font-family: Consolas, "SFMono-Regular", monospace;
        margin-top: 2px;
        word-break: break-word;
    }

    /* Case Integrity Telemetry Bar */
    .cli-telemetry {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px 14px;
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        border-left: 4px solid var(--cli-accent);
        border-radius: 12px;
        padding: 11px 14px;
        margin-bottom: 10px;
    }

    .cli-tel-item {
        padding-right: 6px;
    }

    .cli-tel-k {
        font-size: 0.67rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
    }

    .cli-tel-v {
        font-size: 0.88rem;
        font-weight: 700;
        color: #F3F4F6;
        font-family: Consolas, "SFMono-Regular", monospace;
        margin-top: 2px;
    }

    /* Verdict Banner Card */
    .cli-verdict-card {
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        border-left: 5px solid var(--accent, #3B82F6);
        border-radius: 12px;
        padding: 13px 15px;
        margin: 8px 0 12px 0;
    }

    .cli-verdict-pill {
        display: inline-block;
        background-color: var(--accent, #3B82F6);
        color: #F8FAFC;
        font-size: 0.84rem;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 8px;
    }

    .cli-verdict-row {
        font-size: 0.89rem;
        color: #E2E8F0;
        line-height: 1.48;
        margin: 4px 0;
    }

    /* 4-Column Horizontal Reference Progression Cards */
    .cli-ref-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-top: 4px;
    }

    @media (max-width: 1024px) {
        .cli-ref-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 600px) {
        .cli-ref-grid {
            grid-template-columns: 1fr;
        }
    }

    .cli-ref-card {
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        border-top: 3px solid var(--accent, #3B82F6);
        border-radius: 10px;
        padding: 11px 13px;
    }

    .cli-ref-row {
        display: flex;
        align-items: flex-start;
        gap: 9px;
        padding: 7px 9px;
        border-radius: 9px;
        background: var(--cli-surface-alt);
        border: 1px solid var(--cli-border);
        margin-bottom: 6px;
    }

    .cli-ref-badge {
        display: inline-block;
        text-align: center;
        color: #F8FAFC;
        font-size: 0.71rem;
        font-weight: 800;
        padding: 3px 9px;
        border-radius: 999px;
        margin-bottom: 5px;
    }

    .cli-ref-title {
        font-size: 0.84rem;
        font-weight: 700;
        color: #F3F4F6;
        margin-bottom: 2px;
    }

    .cli-ref-desc {
        font-size: 0.77rem;
        color: #B4BCC8;
        line-height: 1.38;
    }

    /* 3-Step Workflow Row */
    .cli-step-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
    }

    @media (max-width: 800px) {
        .cli-step-grid {
            grid-template-columns: 1fr;
        }
    }

    .cli-step-card {
        background: #202632;
        border: 1px solid var(--cli-border);
        border-radius: 10px;
        padding: 9px 11px;
    }

    .cli-step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 7px;
        background: #1D2D44;
        color: #93C5FD;
        font-weight: 800;
        font-size: 0.74rem;
        margin-bottom: 4px;
    }

    /* Governance Footer */
    .cli-footer {
        margin-top: 18px;
        padding: 12px 16px;
        border-radius: 12px;
        background: var(--cli-surface);
        border: 1px solid var(--cli-border);
        color: #B4BCC8;
        font-size: 0.81rem;
        line-height: 1.48;
    }
</style>
"""


def inject_clinical_theme() -> None:
    """Inject greyish-black PACS clinical CSS styling into the Streamlit page."""
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)


def render_sidebar_brand(title: str, subtitle: str) -> None:
    """Render a compact branded workspace header at the top of the sidebar."""
    st.sidebar.markdown(
        f'<div class="cli-sidebar-brand">'
        f'<div class="cli-sidebar-brand-title">{html.escape(title)}</div>'
        f'<div class="cli-sidebar-brand-sub">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_runtime_tiles(items: Iterable[Tuple[str, str]]) -> None:
    """Render clean two-column runtime telemetry tiles in the sidebar."""
    tiles = "".join(
        f'<div class="cli-status-tile">'
        f'<div class="cli-status-k">{html.escape(k)}</div>'
        f'<div class="cli-status-v">{html.escape(v)}</div>'
        f"</div>"
        for k, v in items
    )
    st.sidebar.markdown(f'<div class="cli-status-grid">{tiles}</div>', unsafe_allow_html=True)


def render_hero_header(eyebrow: str, title_text: str, subtitle: str, pills: List[str]) -> None:
    """Render header eyebrow pill, Streamlit st.title (AppTest-safe), subtitle, and capability pills."""
    st.markdown(f'<div class="cli-eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title_text)
    pill_html = "".join(f'<span class="cli-pill">{html.escape(p)}</span>' for p in pills)
    st.markdown(
        f'<p class="cli-subtitle">{html.escape(subtitle)}</p>'
        f'<div class="cli-pills">{pill_html}</div>',
        unsafe_allow_html=True,
    )


def render_capability_cards(cards: List[Dict[str, str]], columns: int = 2) -> None:
    """Render a compact 2-column or 4-column responsive KPI/capability grid."""
    grid_cls = "cli-kpi-grid cols-4" if columns == 4 else "cli-kpi-grid"
    items_html = "".join(
        f'<div class="cli-kpi" style="--accent:{html.escape(c.get("accent", "#3B82F6"))}">'
        f'<div class="cli-kpi-label">{html.escape(c["label"])}</div>'
        f'<div class="cli-kpi-val">{html.escape(c["value"])}</div>'
        f'<div class="cli-kpi-desc">{html.escape(c["desc"])}</div>'
        f"</div>"
        for c in cards
    )
    st.markdown(f'<div class="{grid_cls}">{items_html}</div>', unsafe_allow_html=True)


def render_telemetry_bar(items: Iterable[Tuple[str, str]]) -> None:
    """Render scan integrity & de-identification telemetry strip."""
    cells = "".join(
        f'<div class="cli-tel-item">'
        f'<div class="cli-tel-k">{html.escape(k)}</div>'
        f'<div class="cli-tel-v">{html.escape(v)}</div>'
        f"</div>"
        for k, v in items
    )
    st.markdown(f'<div class="cli-telemetry">{cells}</div>', unsafe_allow_html=True)


def render_verdict_banner(
    badge_text: str,
    accent_color: str,
    summary: str,
    care_label: str,
    care_value: str,
    action_label: str,
    action_value: str,
) -> None:
    """Render a structured hospital verdict and clinical pathway callout card."""
    safe_color = html.escape(str(accent_color))
    st.markdown(
        f'<div class="cli-verdict-card" style="--accent:{safe_color}">'
        f'<div class="cli-verdict-pill" style="--accent:{safe_color}">{html.escape(badge_text)}</div>'
        f'<div class="cli-verdict-row"><strong>Clinical Summary:</strong> {html.escape(summary)}</div>'
        f'<div class="cli-verdict-row"><strong>{html.escape(care_label)}:</strong> {html.escape(care_value)}</div>'
        f'<div class="cli-verdict-row"><strong>{html.escape(action_label)}:</strong> {html.escape(action_value)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_reference_rows(rows: List[Dict[str, str]], layout: str = "grid") -> None:
    """Render 4-column severity progression ('grid') or compact stacked rows ('list') in current container."""
    if layout == "list":
        html_rows = "".join(
            f'<div class="cli-ref-row">'
            f'<span class="cli-ref-badge" style="background:{html.escape(r["color"])}">{html.escape(r["badge"])}</span>'
            f'<div><div class="cli-ref-title">{html.escape(r["title"])}</div>'
            f'<div class="cli-ref-desc">{html.escape(r["desc"])}</div></div>'
            f"</div>"
            for r in rows
        )
        st.markdown(html_rows, unsafe_allow_html=True)
        return

    cards = "".join(
        f'<div class="cli-ref-card" style="--accent:{html.escape(r["color"])}">'
        f'<span class="cli-ref-badge" style="background:{html.escape(r["color"])}">{html.escape(r["badge"])}</span>'
        f'<div class="cli-ref-title">{html.escape(r["title"])}</div>'
        f'<div class="cli-ref-desc">{html.escape(r["desc"])}</div>'
        f"</div>"
        for r in rows
    )
    st.markdown(f'<div class="cli-ref-grid">{cards}</div>', unsafe_allow_html=True)


def render_workflow_steps(steps: List[Tuple[str, str, str]]) -> None:
    """Render a horizontal 3-step pipeline grid."""
    cards = "".join(
        f'<div class="cli-step-card">'
        f'<div class="cli-step-num">{html.escape(num)}</div>'
        f'<div class="cli-ref-title">{html.escape(title)}</div>'
        f'<div class="cli-ref-desc">{html.escape(desc)}</div>'
        f"</div>"
        for num, title, desc in steps
    )
    st.markdown(f'<div class="cli-step-grid">{cards}</div>', unsafe_allow_html=True)


def render_clinical_footer(disclaimer: str) -> None:
    """Render clinical governance disclaimer footer."""
    st.markdown(
        f'<div class="cli-footer"><strong>Clinical Decision-Support Governance:</strong> {html.escape(disclaimer)}</div>',
        unsafe_allow_html=True,
    )
