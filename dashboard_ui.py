"""Shared appearance, navigation, and chart styling for ShadowPixels."""

import json
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st


SETTINGS = Path(__file__).with_name("appearance.json")
THEME_ICONS = {"Light": "light_mode", "Dark": "dark_mode", "Night": "nights_stay"}
NAVIGATION = {
    "Workspace": (
        ("Overview", "dashboard"),
        ("Hide Message (TX)", "lock"),
        ("Extract Message (RX)", "lock_open"),
        ("Image Quality", "image"),
        ("CNN Detection", "radar"),
    ),
    "Analysis": (
        ("Capacity Testing", "speed"),
        ("Complete System Demo", "play_circle"),
    ),
    "Documentation": (("Evidence Archive", "folder_open"),),
}

# Streamlit uses the same native palette for widgets, dropdown portals and canvas grids.
PALETTES = {
    "Light": {
        "base": 0,
        "backgroundColor": "#f5f8fb",
        "secondaryBackgroundColor": "#ffffff",
        "textColor": "#18283a",
        "primaryColor": "#08706b",
        "linkColor": "#08706b",
        "borderColor": "#c9d7e1",
        "dataframeHeaderBackgroundColor": "#e7eff5",
        "codeBackgroundColor": "#eaf1f6",
        "sidebar": {
            "backgroundColor": "#ffffff",
            "secondaryBackgroundColor": "#edf3f7",
        },
        "greenBackgroundColor": "#e0f4e9", "greenTextColor": "#176044",
        "yellowBackgroundColor": "#fff1d4", "yellowTextColor": "#704800",
        "redBackgroundColor": "#fce8eb", "redTextColor": "#962c43",
        "blueBackgroundColor": "#e1effc", "blueTextColor": "#194e79",
    },
    "Dark": {
        "base": 1,
        "backgroundColor": "#101a2a",
        "secondaryBackgroundColor": "#1b2a3e",
        "textColor": "#e8f0fa",
        "primaryColor": "#0a716d",
        "linkColor": "#61ddca",
        "borderColor": "#384d65",
        "dataframeHeaderBackgroundColor": "#24374d",
        "codeBackgroundColor": "#1b2a3e",
        "sidebar": {
            "backgroundColor": "#152235",
            "secondaryBackgroundColor": "#213349",
        },
        "greenBackgroundColor": "#153b34", "greenTextColor": "#92e5be",
        "yellowBackgroundColor": "#44381f", "yellowTextColor": "#f8d589",
        "redBackgroundColor": "#482936", "redTextColor": "#ffb3bf",
        "blueBackgroundColor": "#203951", "blueTextColor": "#addbff",
    },
    "Night": {
        "base": 1,
        "backgroundColor": "#090d12",
        "secondaryBackgroundColor": "#131b23",
        "textColor": "#cbd7e2",
        "primaryColor": "#116877",
        "linkColor": "#6bc8d6",
        "borderColor": "#2d3b48",
        "dataframeHeaderBackgroundColor": "#1b2730",
        "codeBackgroundColor": "#131b23",
        "sidebar": {
            "backgroundColor": "#0e141b",
            "secondaryBackgroundColor": "#19242d",
        },
        "greenBackgroundColor": "#142c26", "greenTextColor": "#8dcdb0",
        "yellowBackgroundColor": "#332a1c", "yellowTextColor": "#dcc18c",
        "redBackgroundColor": "#3a242b", "redTextColor": "#dfa8b2",
        "blueBackgroundColor": "#172b3a", "blueTextColor": "#9ec4e3",
    },
}


def _saved_appearance():
    try:
        theme = json.loads(SETTINGS.read_text(encoding="utf-8"))["theme"]
    except (OSError, ValueError, KeyError, TypeError):
        return "Dark"
    return theme if isinstance(theme, str) and theme in PALETTES else "Dark"


def _save_appearance():
    # Replace the file atomically so overlapping sessions cannot leave partial JSON.
    pending = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=SETTINGS.parent,
            prefix=".appearance-", suffix=".tmp", delete=False,
        ) as file:
            pending = Path(file.name)
            json.dump({"theme": st.session_state.appearance}, file)
        pending.replace(SETTINGS)
    except OSError:
        if pending is not None:
            with suppress(OSError):
                pending.unlink(missing_ok=True)
        st.session_state.appearance_write_failed = True
    else:
        st.session_state.appearance_write_failed = False


def _native_theme(theme):
    palette = PALETTES[theme]
    return {
        **palette,
        "font": "Segoe UI",
        "headingFont": "Segoe UI",
        "headingFontWeights": [700, 650, 650, 600, 600, 600],
        "headingFontSizes": ["2.25rem", "1.5rem", "1.15rem", "1rem", ".9rem", ".8rem"],
        "baseRadius": "0.75rem",
        "buttonRadius": "0.55rem",
        "showWidgetBorder": True,
        "showSidebarBorder": True,
        "baseFontSize": 15,
        "metricValueFontSize": "1.75rem",
        "metricValueFontWeight": 650,
        "paddingTop": "0.65rem",
        "paddingBottom": "2rem",
        "dataframeBorderColor": palette["borderColor"],
        "dataframeHeaderTextColor": palette["textColor"],
        "codeTextColor": palette["textColor"],
        "chartCategoricalColors": [palette["linkColor"]],
        "sidebar": {**palette["sidebar"], "paddingTop": "0.3rem"},
    }


def _apply_appearance(theme):
    palette = PALETTES[theme]
    st.html(f"""
        <style>
        .st-key-dashboard_brand strong {{ font-size: 1.38rem; letter-spacing: -0.04em; }}
        .st-key-dashboard_brand span {{ color: {palette['linkColor']}; }}
        .st-key-dashboard_brand {{
            padding-bottom: 0.65rem; border-bottom: 1px solid {palette['borderColor']};
        }}
        .st-key-dashboard_sidebar [class*="st-key-dashboard_label"] {{
            margin-top: 0.5rem;
        }}
        .st-key-dashboard_sidebar [class*="st-key-dashboard_label"] p {{
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.13em;
            line-height: 1.5;
        }}
        .st-key-dashboard_nav button {{
            justify-content: flex-start; border: 1px solid transparent;
            min-height: 2.18rem; padding: 0.28rem 0.6rem; text-align: left;
        }}
        .st-key-dashboard_nav button > div {{ justify-content: flex-start; }}
        .st-key-dashboard_nav button p {{ text-align: left; }}
        .st-key-dashboard_nav button:not(:disabled):hover {{
            background: {palette['sidebar']['secondaryBackgroundColor']};
            border-color: {palette['borderColor']}; color: {palette['linkColor']};
        }}
        .st-key-dashboard_nav button:disabled {{
            background: {palette['sidebar']['secondaryBackgroundColor']};
            border-color: {palette['borderColor']}; color: {palette['linkColor']};
            box-shadow: inset 3px 0 {palette['linkColor']}; opacity: 1;
        }}
        .st-key-appearance button[data-selected] {{
            /* Streamlit uses the darker primary-button fill as segment text. */
            color: {palette['linkColor']} !important;
            border-color: {palette['linkColor']};
            background: {palette['sidebar']['secondaryBackgroundColor']};
        }}
        .st-key-dashboard_heading h1 {{ letter-spacing: -0.035em; }}
        </style>
    """)
    # Streamlit 1.68 has two config variants. Its frontend host message applies
    # the third palette without a reload or a server-wide configuration change.
    # Only fixed application palettes are serialized into this same-origin script.
    st.html(
        "<script>window.postMessage({stCommVersion: 1, "
        "type: 'SET_CUSTOM_THEME_CONFIG', themeName: 'ShadowPixels', "
        f"themeInfo: {json.dumps(_native_theme(theme))}}}, window.location.origin);</script>",
        unsafe_allow_javascript=True,
    )


def _open_page(page):
    st.session_state.dashboard_page = page


def dashboard():
    """Render the shared shell and return the current page and appearance."""
    if st.session_state.get("dashboard_page") not in {
        title for entries in NAVIGATION.values() for title, _ in entries
    }:
        st.session_state.dashboard_page = "Overview"
    if "appearance" not in st.session_state:
        st.session_state.appearance = _saved_appearance()

    page = st.session_state.dashboard_page
    with st.sidebar, st.container(key="dashboard_sidebar", gap="xxsmall"):
        with st.container(key="dashboard_brand", gap=None):
            st.markdown(":material/shield_lock: **ShadowPixels**")
            st.caption("Image steganography and analysis")
        with st.container(key="dashboard_nav", gap="xxsmall"):
            for group, entries in NAVIGATION.items():
                with st.container(key=f"dashboard_label_{group.lower()}", gap=None):
                    st.caption(group.upper())
                for title, icon in entries:
                    st.button(
                        title, key=f"nav_{icon}", icon=f":material/{icon}:",
                        width="stretch", type="tertiary", disabled=title == page,
                        on_click=_open_page, args=(title,),
                    )
        with st.container(key="dashboard_label_appearance", gap=None):
            st.caption("APPEARANCE")
        theme = st.segmented_control(
            "Appearance", tuple(PALETTES), key="appearance", required=True,
            format_func=lambda name: f":material/{THEME_ICONS[name]}: {name}",
            label_visibility="collapsed", on_change=_save_appearance,
        )
        st.caption("ShadowPixels | Graduation Project II")
        if st.session_state.get("appearance_write_failed"):
            st.warning("This appearance is available for the current session.")
        _apply_appearance(theme)

    return page, theme


def heading(title, subtitle):
    with st.container(key="dashboard_heading", gap=None):
        st.title(title)
        st.caption(subtitle)


def style_chart(figure, theme):
    palette = PALETTES[theme]
    figure.update_traces(line_color=palette["linkColor"])
    figure.update_layout(
        paper_bgcolor=palette["secondaryBackgroundColor"],
        plot_bgcolor=palette["secondaryBackgroundColor"],
        font={"family": "Segoe UI, sans-serif", "color": palette["textColor"]},
        margin={"l": 20, "r": 24, "t": 24, "b": 20},
    )
    figure.update_xaxes(gridcolor=palette["borderColor"], zerolinecolor=palette["borderColor"])
    figure.update_yaxes(gridcolor=palette["borderColor"], zerolinecolor=palette["borderColor"])
