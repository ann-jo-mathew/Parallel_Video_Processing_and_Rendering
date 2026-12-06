"""Parallel Video Processing and Rendering Optimization System.

Clean, desktop-style Streamlit interface (Jees) integrated with Ann's
sequential video processor (`sequential_processor.py`).
Prepared with clean integration points for upcoming modules:
- `parallel_processor.py` (Maria & Sharvin)
- `performance_metrics.py` (Abhinav)
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from sequential_processor import run_sequential_processing
from simulation.parallel_simulation import build_parallel_simulation
from simulation.sequential_simulation import build_sequential_simulation
from utils.video_utils import (
    VideoReadError,
    extract_simulation_frames,
    format_file_size,
    get_video_metadata,
)

UPLOAD_DIR = Path("temp_uploads")
OUTPUT_DIR = Path("outputs")

NAV_VIEWS = [
    ("Home", "Home"),
    ("Video Processing", "Video Processing"),
    ("Simulation", "Simulation"),
    ("Performance Comparison", "Performance Comparison"),
    ("Outputs", "Outputs"),
]

OPERATION_OPTIONS = {
    "Grayscale": "grayscale",
    "Gaussian Blur": "blur",
    "Canny Edge Detection": "edge",
}


# ---------------------------------------------------------------------------
# Theme Tokens (Dark Navy/Charcoal & Clean Light White/Soft-Grey)
# ---------------------------------------------------------------------------
def get_theme_tokens(theme: str) -> Dict[str, str]:
    """Return refined color tokens for dark and light modes."""
    if theme == "light":
        return {
            "name": "light",
            "color_scheme": "light",
            "bg": "#F4F6FA",
            "surface": "#FFFFFF",
            "surface_alt": "#EEF2F7",
            "topbar_bg": "#FFFFFF",
            "border": "#D5DDE9",
            "border_strong": "#B6C2D4",
            "text": "#0F172A",
            "text_muted": "#475569",
            "text_subtle": "#64748B",
            "accent": "#4338CA",
            "accent_hover": "#3730A3",
            "accent_soft": "#E0E7FF",
            "success": "#15803D",
            "success_bg": "#DCFCE7",
            "success_border": "#86EFAC",
            "warning": "#B45309",
            "warning_bg": "#FEF3C7",
            "warning_border": "#FCD34D",
            "pending_bg": "#E2E8F0",
            "pending_text": "#334155",
            "pending_border": "#CBD5E1",
            "shadow": "0 1px 3px rgba(15, 23, 42, 0.06)",
        }
    return {
        "name": "dark",
        "color_scheme": "dark",
        "bg": "#0D1117",
        "surface": "#161B26",
        "surface_alt": "#1D2433",
        "topbar_bg": "#121722",
        "border": "#273043",
        "border_strong": "#38445E",
        "text": "#F1F5F9",
        "text_muted": "#94A3B8",
        "text_subtle": "#64748B",
        "accent": "#6366F1",
        "accent_hover": "#4F46E5",
        "accent_soft": "rgba(99, 102, 241, 0.16)",
        "success": "#4ADE80",
        "success_bg": "rgba(34, 197, 94, 0.14)",
        "success_border": "rgba(34, 197, 94, 0.42)",
        "warning": "#FBBF24",
        "warning_bg": "rgba(245, 158, 11, 0.14)",
        "warning_border": "rgba(245, 158, 11, 0.42)",
        "pending_bg": "rgba(100, 116, 139, 0.22)",
        "pending_text": "#CBD5E1",
        "pending_border": "rgba(148, 163, 184, 0.35)",
        "shadow": "0 1px 4px rgba(0, 0, 0, 0.32)",
    }


def inject_theme_css(t: Dict[str, str]) -> None:
    """Inject theme CSS directly into the DOM using st.html so toggles apply cleanly."""
    css = f"""
    <style id="pvpr-theme-{t['name']}">
    :root {{
        color-scheme: {t['color_scheme']};
    }}

    /* Hide sidebar and Streamlit top header/chrome completely so nothing overlays topbar clicks */
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    [data-testid="stHeader"],
    [data-testid="stDecoration"],
    header.stAppHeader,
    #MainMenu,
    footer {{
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
        height: 0 !important;
        min-height: 0 !important;
    }}

    /* Collapse the st.html wrapper holding the <style> block so it never blocks clicks */
    [data-testid="stElementContainer"]:has(style[id^="pvpr-theme-"]) {{
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        pointer-events: none !important;
    }}

    .st-key-pv_topbar {{
        position: relative !important;
        z-index: 1000 !important;
        background-color: {t['topbar_bg']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        padding: 0.55rem 0.85rem !important;
        margin-bottom: 1.25rem !important;
        box-shadow: {t['shadow']} !important;
    }}
    .st-key-pv_topbar button {{
        position: relative !important;
        z-index: 1001 !important;
        pointer-events: auto !important;
        cursor: pointer !important;
        white-space: nowrap !important;
    }}

    /* Root canvas */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stBottom"] {{
        background-color: {t['bg']} !important;
        color: {t['text']} !important;
    }}

    .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding-top: 1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1220px !important;
        background-color: transparent !important;
    }}

    /* Typography across all elements */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp li, .stApp label,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p {{
        color: {t['text']} !important;
    }}
    .stCaption, [data-testid="stCaptionContainer"] p {{
        color: {t['text_muted']} !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {t['surface']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        box-shadow: {t['shadow']} !important;
    }}

    .pv-brand {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }}
    .pv-logo {{
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background-color: {t['accent']};
        color: #FFFFFF !important;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        flex-shrink: 0;
    }}
    .pv-brand-title {{
        font-weight: 700;
        font-size: 0.95rem;
        color: {t['text']} !important;
        line-height: 1.15;
    }}
    .pv-brand-sub {{
        font-size: 0.72rem;
        color: {t['text_muted']} !important;
    }}

    /* Hero, section headers, tiles */
    .pv-hero {{
        background-color: {t['surface']};
        border: 1px solid {t['border']};
        border-left: 4px solid {t['accent']};
        border-radius: 12px;
        padding: 1.6rem 1.75rem;
        box-shadow: {t['shadow']};
        margin-bottom: 1.2rem;
    }}
    .pv-title {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {t['text']} !important;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }}
    .pv-subtitle {{
        font-size: 0.96rem;
        color: {t['text_muted']} !important;
        margin: 0;
        line-height: 1.5;
        max-width: 720px;
    }}
    .pv-section-head {{
        font-size: 1.12rem;
        font-weight: 650;
        color: {t['text']} !important;
        margin: 0 0 0.2rem 0;
    }}
    .pv-section-desc {{
        font-size: 0.87rem;
        color: {t['text_muted']} !important;
        margin: 0 0 0.95rem 0;
    }}
    .pv-tile {{
        background-color: {t['surface']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: {t['shadow']};
        height: 100%;
    }}
    .pv-tile-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {t['text_subtle']} !important;
        margin-bottom: 0.25rem;
    }}
    .pv-tile-val {{
        font-size: 1.16rem;
        font-weight: 700;
        color: {t['text']} !important;
    }}
    .pv-tile-sub {{
        font-size: 0.78rem;
        color: {t['text_muted']} !important;
        margin-top: 0.2rem;
    }}

    /* Simulation cards */
    .pv-notice-sim {{
        background-color: {t['warning_bg']};
        border: 1px solid {t['warning_border']};
        border-radius: 10px;
        padding: 0.72rem 1rem;
        font-size: 0.85rem;
        color: {t['text']} !important;
        margin-bottom: 1rem;
    }}
    .pv-worker-card {{
        background-color: {t['surface_alt']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 0.85rem;
        margin-bottom: 0.75rem;
    }}
    .pv-worker-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
        gap: 0.5rem;
    }}
    .pv-badge {{
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
    }}
    .badge-pending, .badge-idle {{
        background-color: {t['pending_bg']};
        color: {t['pending_text']} !important;
        border: 1px solid {t['pending_border']};
    }}
    .badge-processing {{
        background-color: {t['warning_bg']};
        color: {t['warning']} !important;
        border: 1px solid {t['warning_border']};
    }}
    .badge-completed {{
        background-color: {t['success_bg']};
        color: {t['success']} !important;
        border: 1px solid {t['success_border']};
    }}
    .pv-frame-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(98px, 1fr));
        gap: 0.5rem;
        margin-top: 0.45rem;
    }}
    .pv-frame-item {{
        background-color: {t['surface']};
        border: 1px solid {t['border']};
        border-radius: 8px;
        padding: 0.35rem;
        text-align: center;
    }}
    .pv-frame-item.state-processing {{
        border: 2px solid {t['warning']};
    }}
    .pv-frame-item.state-completed {{
        border: 2px solid {t['success']};
    }}
    .pv-frame-item img {{
        width: 100%;
        height: 58px;
        object-fit: cover;
        border-radius: 5px;
        display: block;
        margin-bottom: 0.25rem;
    }}
    .pv-frame-meta {{
        display: flex;
        justify-content: space-between;
        font-size: 0.7rem;
        font-weight: 600;
        color: {t['text']} !important;
        margin-bottom: 0.2rem;
    }}

    /* Empty states */
    .pv-empty {{
        background-color: {t['surface']};
        border: 1px dashed {t['border_strong']};
        border-radius: 12px;
        padding: 1.75rem 1.35rem;
        text-align: center;
    }}
    .pv-empty h4 {{
        margin: 0 0 0.3rem 0;
        color: {t['text']} !important;
        font-size: 1rem;
    }}
    .pv-empty p {{
        margin: 0;
        color: {t['text_muted']} !important;
        font-size: 0.87rem;
    }}

    /* Streamlit 1.61.1 buttons (data-testid="stBaseButton-*") */
    button[data-testid="stBaseButton-primary"] {{
        background-color: {t['accent']} !important;
        border: 1px solid {t['accent']} !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] span {{
        color: #FFFFFF !important;
    }}
    button[data-testid="stBaseButton-primary"]:hover {{
        background-color: {t['accent_hover']} !important;
        border-color: {t['accent_hover']} !important;
    }}

    button[data-testid="stBaseButton-secondary"],
    [data-testid="stDownloadButton"] button {{
        background-color: {t['surface']} !important;
        border: 1px solid {t['border_strong']} !important;
        color: {t['text']} !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    button[data-testid="stBaseButton-secondary"] p,
    button[data-testid="stBaseButton-secondary"] span,
    [data-testid="stDownloadButton"] button p {{
        color: {t['text']} !important;
    }}
    button[data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {{
        background-color: {t['surface_alt']} !important;
        border-color: {t['accent']} !important;
    }}

    /* File uploader, inputs, selectboxes, expanders, alerts */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {t['surface']} !important;
        border: 1px dashed {t['border_strong']} !important;
        border-radius: 10px !important;
        color: {t['text']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] * {{
        color: {t['text']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {t['surface_alt']} !important;
        border: 1px solid {t['border_strong']} !important;
        color: {t['text']} !important;
    }}
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {{
        background-color: {t['surface']} !important;
        border-color: {t['border_strong']} !important;
        color: {t['text']} !important;
    }}
    [data-baseweb="select"] span,
    [data-baseweb="input"] input {{
        color: {t['text']} !important;
    }}
    [data-baseweb="popover"] > div,
    ul[role="listbox"] {{
        background-color: {t['surface']} !important;
        border: 1px solid {t['border']} !important;
        color: {t['text']} !important;
    }}
    ul[role="listbox"] li {{
        color: {t['text']} !important;
    }}
    ul[role="listbox"] li:hover {{
        background-color: {t['surface_alt']} !important;
    }}
    [data-testid="stNumberInput"] button {{
        background-color: {t['surface_alt']} !important;
        color: {t['text']} !important;
        border-color: {t['border']} !important;
    }}
    [data-testid="stExpander"] {{
        background-color: {t['surface']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stAlert"] {{
        background-color: {t['surface_alt']} !important;
        border: 1px solid {t['border']} !important;
        color: {t['text']} !important;
    }}
    [data-testid="stAlert"] p {{
        color: {t['text']} !important;
    }}
    code, pre {{
        background-color: {t['surface_alt']} !important;
        color: {t['text']} !important;
        border: 1px solid {t['border']} !important;
    }}
    hr {{
        border-color: {t['border']} !important;
    }}
    </style>
    """
    st.html(css, unsafe_allow_javascript=True)


# ---------------------------------------------------------------------------
# Helpers & Session State
# ---------------------------------------------------------------------------
def _detect_optional_module(module_name: str, attr_name: str) -> Optional[Any]:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr_name, None)
    except ImportError:
        return None


def init_session_state() -> None:
    cpu_total = os.cpu_count() or 4
    defaults = {
        "active_view": "Home",
        "theme_mode": "dark",
        "video_path": None,
        "video_meta": None,
        "upload_signature": None,
        "operation_label": "Grayscale",
        "worker_count": min(4, max(2, cpu_total)),
        "batch_size": 10,
        "sim_sample_count": 12,
        "sim_data": None,
        "sim_wave": 1,
        "seq_result": None,
        "par_result": None,
        "metrics_result": None,
        "comparison_revealed": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _toggle_theme() -> None:
    st.session_state.theme_mode = (
        "light" if st.session_state.theme_mode == "dark" else "dark"
    )


def _set_view(view_key: str) -> None:
    st.session_state.active_view = view_key


def _remove_video() -> None:
    st.session_state.video_path = None
    st.session_state.video_meta = None
    st.session_state.upload_signature = None
    clear_run_results()


def _reset_simulation() -> None:
    st.session_state.sim_data = None
    st.session_state.sim_wave = 1


def _step_sim(delta: int, max_wave: int) -> None:
    current = int(st.session_state.get("sim_wave", 0))
    st.session_state.sim_wave = max(0, min(max_wave, current + delta))


def _jump_sim(target: int) -> None:
    st.session_state.sim_wave = target


def clear_run_results() -> None:
    st.session_state.sim_data = None
    st.session_state.sim_wave = 1
    st.session_state.seq_result = None
    st.session_state.par_result = None
    st.session_state.metrics_result = None
    st.session_state.comparison_revealed = False


def reset_configuration() -> None:
    cpu_total = os.cpu_count() or 4
    st.session_state.operation_label = "Grayscale"
    st.session_state.worker_count = min(4, max(2, cpu_total))
    st.session_state.batch_size = 10
    st.session_state.sim_sample_count = 12
    clear_run_results()


def tile_html(label: str, value: str, sub: str = "") -> str:
    sub_block = f'<div class="pv-tile-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="pv-tile">'
        f'<div class="pv-tile-label">{label}</div>'
        f'<div class="pv-tile-val">{value}</div>'
        f'{sub_block}'
        f'</div>'
    )


def frame_card_html(frame_info: Dict[str, Any]) -> str:
    state = frame_info["state"]
    return (
        f'<div class="pv-frame-item state-{state}">'
        f'<img src="{frame_info["image_uri"]}" alt="Frame {frame_info["frame_idx"]}" />'
        f'<div class="pv-frame-meta">'
        f'<span>F#{frame_info["frame_idx"]}</span>'
        f'<span>W{frame_info["worker_id"]}</span>'
        f'</div>'
        f'<span class="pv-badge badge-{state}">{state.capitalize()}</span>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Compact Top Navigation Bar
# ---------------------------------------------------------------------------
def render_top_navbar() -> None:
    theme = st.session_state.theme_mode
    active = st.session_state.active_view

    with st.container(border=True, key="pv_topbar"):
        cols = st.columns(
            [1.8, 0.85, 1.35, 1.05, 1.75, 0.9, 1.05],
            gap="small",
            vertical_alignment="center",
        )

        with cols[0]:
            st.markdown(
                """
                <div class="pv-brand">
                    <div class="pv-logo">PV</div>
                    <div>
                        <div class="pv-brand-title">PVPR Studio</div>
                        <div class="pv-brand-sub">Video Processing</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for idx, (view_key, view_label) in enumerate(NAV_VIEWS, start=1):
            with cols[idx]:
                btn_type = "primary" if active == view_key else "secondary"
                st.button(
                    view_label,
                    key=f"nav_{view_key}",
                    type=btn_type,
                    use_container_width=True,
                    on_click=_set_view,
                    args=(view_key,),
                )

        with cols[6]:
            toggle_label = "☀️ Light" if theme == "dark" else "🌙 Dark"
            st.button(
                toggle_label,
                key="theme_toggle_btn",
                type="secondary",
                use_container_width=True,
                on_click=_toggle_theme,
                help="Toggle between Dark Mode and Light Mode",
            )


# ---------------------------------------------------------------------------
# View 1: Home (Simple Welcome, Upload Video CTA, Simple Workflow)
# ---------------------------------------------------------------------------
def render_home_view() -> None:
    meta = st.session_state.video_meta

    st.markdown(
        """
        <div class="pv-hero">
            <h1 class="pv-title">Parallel Video Processing & Rendering Optimization</h1>
            <p class="pv-subtitle">
                Upload a video, apply an image-processing filter sequentially or in parallel,
                explore frame distribution in the simulation, and download your processed video.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, _ = st.columns([1.3, 1.3, 3.0], gap="small")
    with c1:
        st.button(
            "Upload Video",
            type="primary",
            use_container_width=True,
            key="home_upload_cta",
            on_click=_set_view,
            args=("Video Processing",),
        )
    with c2:
        st.button(
            "Open Simulation",
            type="secondary",
            use_container_width=True,
            key="home_sim_cta",
            on_click=_set_view,
            args=("Simulation",),
        )

    if meta:
        st.info(f"Loaded video: **{meta['filename']}** ({meta['resolution']}, {meta['frame_count']} frames)")

    st.write("")
    st.markdown('<div class="pv-section-head">Workflow</div>', unsafe_allow_html=True)
    wf_cols = st.columns(4, gap="small")
    steps = [
        ("1. Upload", "Import an MP4, AVI, or MOV video and check its details."),
        ("2. Process", "Pick Grayscale, Gaussian Blur, or Canny Edge and run processing."),
        ("3. Simulate", "See how frames flow through one worker vs multiple workers."),
        ("4. Compare & Save", "Compare execution results and download output videos."),
    ]
    for col, (title, desc) in zip(wf_cols, steps):
        with col:
            st.markdown(tile_html(title, desc), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# View 2: Video Processing
# ---------------------------------------------------------------------------
def render_video_processing_view() -> None:
    st.markdown('<div class="pv-section-head">Video Processing</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pv-section-desc">Upload your video, choose processing settings, and run execution.</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload Video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
        accept_multiple_files=False,
    )

    if uploaded is not None:
        signature = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.upload_signature != signature:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            dest_path = UPLOAD_DIR / Path(uploaded.name).name
            dest_path.write_bytes(uploaded.getvalue())
            try:
                meta = get_video_metadata(dest_path)
                st.session_state.video_path = str(dest_path)
                st.session_state.video_meta = meta
                st.session_state.upload_signature = signature
                clear_run_results()
            except (VideoReadError, ValueError, FileNotFoundError) as exc:
                st.session_state.video_path = None
                st.session_state.video_meta = None
                st.session_state.upload_signature = None
                st.error(f"Could not read video: {exc}")
                return

    meta = st.session_state.video_meta
    if not meta:
        st.markdown(
            """
            <div class="pv-empty">
                <h4>No Video Uploaded</h4>
                <p>Select or drag an MP4, AVI, or MOV file above to view its preview and details.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    col_prev, col_meta = st.columns([1.05, 1.35], gap="large")
    with col_prev:
        st.video(meta["file_path"])
        st.button(
            "Remove Video",
            type="secondary",
            use_container_width=True,
            on_click=_remove_video,
        )

    with col_meta:
        r1 = st.columns(3, gap="small")
        r1[0].markdown(tile_html("Filename", meta["filename"], meta["extension"].upper()), unsafe_allow_html=True)
        r1[1].markdown(tile_html("File Size", meta["file_size_label"]), unsafe_allow_html=True)
        r1[2].markdown(tile_html("Resolution", meta["resolution"]), unsafe_allow_html=True)
        st.write("")
        r2 = st.columns(3, gap="small")
        r2[0].markdown(tile_html("FPS", f"{meta['fps']}"), unsafe_allow_html=True)
        r2[1].markdown(tile_html("Duration", meta["duration_label"]), unsafe_allow_html=True)
        r2[2].markdown(tile_html("Frame Count", f"{meta['frame_count']:,}"), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="pv-section-head">Processing Settings</div>', unsafe_allow_html=True)

    cpu_total = os.cpu_count() or 4
    max_workers = max(8, cpu_total * 2)

    c1, c2, c3, c4 = st.columns([1.5, 1.0, 1.0, 0.9], gap="medium")
    with c1:
        op_names = list(OPERATION_OPTIONS.keys())
        chosen_op = st.selectbox(
            "Operation",
            options=op_names,
            index=op_names.index(st.session_state.operation_label),
        )
        if chosen_op != st.session_state.operation_label:
            st.session_state.operation_label = chosen_op
            clear_run_results()

    with c2:
        workers = st.number_input(
            "Worker Count",
            min_value=2,
            max_value=max_workers,
            value=int(st.session_state.worker_count),
            step=1,
            help="Used when parallel processing is integrated.",
        )
        if int(workers) != st.session_state.worker_count:
            st.session_state.worker_count = int(workers)
            st.session_state.sim_data = None
            st.session_state.par_result = None
            st.session_state.metrics_result = None
            st.session_state.comparison_revealed = False

    with c3:
        batch_size = st.number_input(
            "Batch Size",
            min_value=1,
            max_value=500,
            value=int(st.session_state.batch_size),
            step=1,
            help="Frames per worker batch for parallel execution.",
        )
        if int(batch_size) != st.session_state.batch_size:
            st.session_state.batch_size = int(batch_size)
            st.session_state.sim_data = None
            st.session_state.par_result = None
            st.session_state.metrics_result = None
            st.session_state.comparison_revealed = False

    with c4:
        st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
        st.button(
            "Reset",
            type="secondary",
            use_container_width=True,
            on_click=reset_configuration,
        )

    st.write("")
    op_key = OPERATION_OPTIONS[st.session_state.operation_label]
    b1, b2, b3 = st.columns([1.2, 1.2, 1.0], gap="medium")

    with b1:
        run_seq = st.button("Run Sequential", type="primary", use_container_width=True)
    with b2:
        run_par = st.button("Run Parallel", type="secondary", use_container_width=True)
    with b3:
        st.button(
            "View Outputs",
            type="secondary",
            use_container_width=True,
            on_click=_set_view,
            args=("Outputs",),
        )

    if run_seq:
        bar = st.progress(0.0, text="Processing frames sequentially...")
        try:
            def _on_prog(done: int, total: int) -> None:
                bar.progress(done / max(1, total), text=f"Sequential frame {done} / {total}")

            seq_res = run_sequential_processing(
                video_path=meta["file_path"],
                operation=op_key,
                output_dir=OUTPUT_DIR,
                progress_callback=_on_prog,
            )
            st.session_state.seq_result = seq_res
            bar.progress(1.0, text="Sequential processing complete.")
            st.success(
                f"Sequential processing completed ({seq_res['frame_count']} frames) — "
                f"Processing: {seq_res['processing_time']:.3f}s · Total: {seq_res['total_time']:.3f}s."
            )
        except Exception as exc:
            st.error(f"Sequential processing failed: {exc}")

    if run_par:
        parallel_fn = _detect_optional_module("parallel_processor", "run_parallel_processing")
        if callable(parallel_fn):
            with st.spinner(f"Running parallel processing ({st.session_state.worker_count} workers)..."):
                try:
                    par_res = parallel_fn(
                        video_path=meta["file_path"],
                        operation=op_key,
                        worker_count=st.session_state.worker_count,
                        batch_size=st.session_state.batch_size,
                        output_dir=OUTPUT_DIR,
                    )
                    st.session_state.par_result = par_res
                    st.success(
                        f"Parallel processing completed ({par_res['frame_count']} frames) — "
                        f"Processing: {par_res['processing_time']:.3f}s · Total: {par_res['total_time']:.3f}s."
                    )
                except Exception as exc:
                    st.error(f"Parallel processing failed: {exc}")
        else:
            st.info("Parallel execution (`parallel_processor.py`) is pending integration from Maria & Sharvin.")


# ---------------------------------------------------------------------------
# View 3: Simulation
# ---------------------------------------------------------------------------
def _prepare_simulation() -> None:
    meta = st.session_state.video_meta
    if not meta:
        return
    op_key = OPERATION_OPTIONS[st.session_state.operation_label]
    sample_frames, updated_meta = extract_simulation_frames(
        meta["file_path"], max_frames=st.session_state.sim_sample_count
    )
    seq_sim = build_sequential_simulation(
        sample_frames=sample_frames,
        total_video_frames=updated_meta["frame_count"],
        operation=op_key,
    )
    par_sim = build_parallel_simulation(
        sample_frames=sample_frames,
        total_video_frames=updated_meta["frame_count"],
        worker_count=st.session_state.worker_count,
        batch_size=st.session_state.batch_size,
        operation=op_key,
    )
    st.session_state.sim_data = {"sequential": seq_sim, "parallel": par_sim}
    st.session_state.sim_wave = 1 if seq_sim["total_waves"] >= 1 else 0


def render_simulation_view() -> None:
    st.markdown('<div class="pv-section-head">Processing Simulation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pv-section-desc">Visual walkthrough of single-worker sequential vs multi-worker batch frame processing.</div>',
        unsafe_allow_html=True,
    )

    meta = st.session_state.video_meta
    if not meta:
        st.markdown(
            """
            <div class="pv-empty">
                <h4>No Video Loaded</h4>
                <p>Upload a video in Video Processing first to extract real frames for the simulation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.button(
            "Go to Video Processing",
            type="primary",
            on_click=_set_view,
            args=("Video Processing",),
        )
        return

    st.markdown(
        """
        <div class="pv-notice-sim">
            <b>Visual Simulation:</b> Shows real extracted video frames and deterministic worker/batch assignments.
            Actual benchmark timings are measured separately.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.2, 1.0, 0.9], gap="medium")
    with c1:
        st.session_state.sim_sample_count = st.slider(
            "Displayed Frames",
            min_value=4,
            max_value=min(24, max(4, meta["frame_count"])),
            value=min(st.session_state.sim_sample_count, max(4, meta["frame_count"])),
        )
    with c2:
        st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        run_sim = st.button("Run Simulation", type="primary", use_container_width=True)
    with c3:
        st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        st.button(
            "Reset",
            type="secondary",
            use_container_width=True,
            key="sim_reset",
            on_click=_reset_simulation,
        )

    if run_sim:
        with st.spinner("Extracting real frames..."):
            _prepare_simulation()

    sim_data = st.session_state.sim_data
    if not sim_data:
        st.info("Click **Run Simulation** to inspect sequential and parallel frame processing.")
        return

    seq_sim = sim_data["sequential"]
    par_sim = sim_data["parallel"]
    max_wave = max(seq_sim["total_waves"], par_sim["total_waves"])
    if st.session_state.sim_wave > max_wave:
        st.session_state.sim_wave = max_wave

    n1, n2, n3, n4 = st.columns([0.85, 0.85, 1.15, 2.15], gap="small", vertical_alignment="center")
    with n1:
        st.button(
            "Prev Step",
            use_container_width=True,
            disabled=st.session_state.sim_wave <= 0,
            on_click=_step_sim,
            args=(-1, max_wave),
        )
    with n2:
        st.button(
            "Next Step",
            use_container_width=True,
            disabled=st.session_state.sim_wave >= max_wave,
            on_click=_step_sim,
            args=(1, max_wave),
        )
    with n3:
        st.button(
            "Restored Order",
            use_container_width=True,
            on_click=_jump_sim,
            args=(max_wave,),
        )
    with n4:
        st.slider(
            "Step",
            min_value=0,
            max_value=max_wave,
            key="sim_wave",
            label_visibility="collapsed",
        )

    wave = st.session_state.sim_wave
    seq_w = seq_sim["waves"][min(wave, seq_sim["total_waves"])]
    par_w = par_sim["waves"][min(wave, par_sim["total_waves"])]

    st.caption(f"Step **{wave} / {max_wave}** · Total Video Frames: **{meta['frame_count']:,}**")

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        with st.container(border=True):
            st.markdown(f"**Sequential** · 1 Worker (`{seq_sim['full_range_label']}`)")
            st.progress(seq_w["progress_pct"] / 100.0)
            st.caption(f"Status: **{seq_w['worker_status'].capitalize()}** · {seq_w['completed_count']} / {seq_w['total_sample']} completed")
            cards = "".join(frame_card_html(f) for f in seq_w["frames"])
            st.markdown(f'<div class="pv-frame-grid">{cards}</div>', unsafe_allow_html=True)

    with right_col:
        with st.container(border=True):
            st.markdown(f"**Parallel** · {par_sim['worker_count']} Workers (Batch: {par_sim['batch_size']})")
            st.progress(par_w["progress_pct"] / 100.0)
            st.caption(f"Batches: **{par_sim['total_batches']}** · {par_w['completed_count']} / {par_w['total_sample']} completed")

            for w_view in par_w["workers"]:
                w_st = w_view["status"]
                active_txt = (
                    f"Processing F#{w_view['active_frame_idx']}"
                    if w_view["active_frame_idx"] is not None
                    else ("Completed" if w_st == "completed" else ("No batches" if w_st == "unassigned" else "Waiting"))
                )
                badge_cls = "badge-idle" if w_st in ("idle", "unassigned") else f"badge-{w_st}"
                if w_view["frames"]:
                    w_cards = "".join(frame_card_html(f) for f in w_view["frames"])
                    body_html = f'<div class="pv-frame-grid">{w_cards}</div>'
                else:
                    body_html = '<div style="font-size:0.78rem;opacity:0.7;">No sampled frames in this worker batch range.</div>'

                st.markdown(
                    f"""
                    <div class="pv-worker-card">
                        <div class="pv-worker-top">
                            <div>
                                <b>{w_view['worker_label']}</b>
                                <span style="font-size:0.78rem;margin-left:0.45rem;opacity:0.75;">
                                    Frames: {w_view['total_full_frames']} ({w_view['ranges_label']})
                                </span>
                            </div>
                            <span class="pv-badge {badge_cls}">{active_txt}</span>
                        </div>
                        {body_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("**Frame Collection & Order Restoration**")
    o1, o2 = st.columns(2, gap="large")
    with o1:
        st.caption("Collected Order (From Workers)")
        buf = par_w["collected_buffer"]
        if buf:
            st.code(" → ".join(f"F#{i['frame_idx']} (W{i['worker_id']})" for i in buf), language=None)
        else:
            st.info("Advance to Step 1+ to see worker collection order.")
    with o2:
        st.caption("Restored Playback Order (Sorted by Index)")
        restored = par_w["restored_order"]
        if restored:
            st.code(" → ".join(f"F#{i['frame_idx']}" for i in restored), language=None)
        else:
            st.info("Frames are sorted by index before rendering.")

    with st.expander("Batch Distribution Table"):
        df = pd.DataFrame(par_sim["batches"]).rename(
            columns={
                "batch_id": "Batch",
                "worker_id": "Worker",
                "start_frame": "Start",
                "end_frame": "End",
                "frame_count": "Count",
                "range_label": "Range",
            }
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# View 4: Performance Comparison (Placeholder Layout Until Metrics Integrated)
# ---------------------------------------------------------------------------
def render_comparison_view() -> None:
    st.markdown('<div class="pv-section-head">Performance Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pv-section-desc">Compare measured execution time, speedup, parallel efficiency, and improvement.</div>',
        unsafe_allow_html=True,
    )

    seq_res = st.session_state.seq_result
    par_res = st.session_state.par_result
    metrics_fn = _detect_optional_module("performance_metrics", "compute_performance_metrics")

    c1, c2, c3 = st.columns([1.2, 1.2, 1.0], gap="medium")
    with c1:
        st.markdown(
            tile_html(
                "Sequential Status",
                "Completed" if seq_res else "Awaiting Run",
                f"{seq_res['processing_time']:.3f}s processing" if seq_res else "Run Sequential in Video Processing",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            tile_html(
                "Parallel Status",
                "Completed" if par_res else "Awaiting Run",
                f"{par_res['processing_time']:.3f}s processing" if par_res else "Pending parallel_processor.py",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        compare_clicked = st.button("Compare Results", type="primary", use_container_width=True)

    if compare_clicked:
        if not seq_res or not par_res:
            st.warning("Both sequential and parallel runs are required before comparing results.")
        elif not callable(metrics_fn):
            st.info("Performance metrics module (`performance_metrics.py`) is pending integration from Abhinav.")
        else:
            st.session_state.metrics_result = metrics_fn(seq_res, par_res)
            st.session_state.comparison_revealed = True

    st.write("")
    metrics = st.session_state.metrics_result if st.session_state.comparison_revealed else None

    k = st.columns(5, gap="small")
    k[0].markdown(
        tile_html("Sequential Time", f"{seq_res['processing_time']:.3f}s" if (metrics and seq_res) else "—", "Awaiting comparison" if not metrics else f"Total: {seq_res['total_time']:.3f}s"),
        unsafe_allow_html=True,
    )
    k[1].markdown(
        tile_html("Parallel Time", f"{par_res['processing_time']:.3f}s" if (metrics and par_res) else "—", "Awaiting comparison" if not metrics else f"Total: {par_res['total_time']:.3f}s"),
        unsafe_allow_html=True,
    )
    k[2].markdown(
        tile_html("Speedup", f"{metrics['processing_speedup']:.2f}×" if metrics else "—", "Awaiting results" if not metrics else f"End-to-End: {metrics['end_to_end_speedup']:.2f}×"),
        unsafe_allow_html=True,
    )
    k[3].markdown(
        tile_html("Efficiency", f"{metrics['parallel_efficiency_pct']:.1f}%" if metrics else "—", "Awaiting results" if not metrics else f"{metrics['worker_count']} workers"),
        unsafe_allow_html=True,
    )
    k[4].markdown(
        tile_html("Improvement", f"{metrics['processing_improvement_pct']:.1f}%" if metrics else "—", "Awaiting results" if not metrics else "Time reduction"),
        unsafe_allow_html=True,
    )

    st.write("")
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        with st.container(border=True):
            st.markdown("**Execution Time Chart**")
            if metrics and seq_res and par_res:
                chart_df = pd.DataFrame(
                    {
                        "Stage": ["Decoding", "Processing", "Rendering", "Total"],
                        "Sequential (s)": [seq_res["decoding_time"], seq_res["processing_time"], seq_res["rendering_time"], seq_res["total_time"]],
                        "Parallel (s)": [par_res["decoding_time"], par_res["processing_time"], par_res["rendering_time"], par_res["total_time"]],
                    }
                ).set_index("Stage")
                st.bar_chart(chart_df)
            else:
                st.markdown(
                    '<div class="pv-empty"><h4>Awaiting Results</h4><p>Execution time chart will appear after both runs complete and Compare Results is clicked.</p></div>',
                    unsafe_allow_html=True,
                )
    with ch2:
        with st.container(border=True):
            st.markdown("**Speedup & Efficiency Chart**")
            if metrics:
                spd_df = pd.DataFrame(
                    {
                        "Metric": ["Processing Speedup (×)", "End-to-End Speedup (×)"],
                        "Value": [metrics["processing_speedup"], metrics["end_to_end_speedup"]],
                    }
                ).set_index("Metric")
                st.bar_chart(spd_df)
            else:
                st.markdown(
                    '<div class="pv-empty"><h4>Awaiting Results</h4><p>Speedup and efficiency chart will appear once Abhinav\'s metrics module is connected.</p></div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# View 5: Outputs
# ---------------------------------------------------------------------------
def _render_output_slot(title: str, result: Optional[Dict[str, Any]], empty_text: str, key_id: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not result:
            st.markdown(
                f"""
                <div class="pv-empty" style="margin-top:0.5rem;">
                    <h4>No Output Yet</h4>
                    <p>{empty_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        out_path = Path(result["output_path"])
        if out_path.exists():
            st.video(str(out_path))
            st.caption(
                f"Frames: **{result['frame_count']}** · FPS: **{result['fps']}** · "
                f"Resolution: **{result['resolution']}** · Size: **{format_file_size(result.get('output_size_bytes', out_path.stat().st_size))}**"
            )
            with open(out_path, "rb") as fh:
                st.download_button(
                    label=f"Download {title}",
                    data=fh,
                    file_name=out_path.name,
                    mime="video/mp4" if out_path.suffix.lower() == ".mp4" else "video/x-msvideo",
                    key=f"dl_{key_id}",
                    type="primary",
                    use_container_width=True,
                )
        else:
            st.error(f"Output file not found: {out_path}")


def render_outputs_view() -> None:
    st.markdown('<div class="pv-section-head">Outputs</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pv-section-desc">Preview and download processed sequential and parallel videos.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        _render_output_slot(
            "Sequential Output",
            st.session_state.seq_result,
            "Run Sequential in Video Processing to render this video.",
            "seq",
        )
    with c2:
        _render_output_slot(
            "Parallel Output",
            st.session_state.par_result,
            "Ready for parallel output once Maria & Sharvin's module is integrated.",
            "par",
        )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PVPR Studio · Parallel Video Processing",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    init_session_state()
    tokens = get_theme_tokens(st.session_state.theme_mode)
    inject_theme_css(tokens)

    render_top_navbar()

    view = st.session_state.active_view
    if view == "Home":
        render_home_view()
    elif view == "Video Processing":
        render_video_processing_view()
    elif view == "Simulation":
        render_simulation_view()
    elif view == "Performance Comparison":
        render_comparison_view()
    elif view == "Outputs":
        render_outputs_view()


if __name__ == "__main__":
    main()
