"""Entry point: top navigation bar and shared styling for every page.

Run from the repository root:
    streamlit run app/Home.py

The page files themselves are unchanged. Because st.navigation() lists them
here, Streamlit no longer builds the sidebar menu from the pages/ folder.
"""

from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Helmet Wearing Detection", page_icon="⛑️", layout="wide")

# Shared look: works in light and dark theme because colours are semi-transparent.
st.markdown(
    """
    <style>
    .block-container { padding-top: 2.2rem; max-width: 1150px; }
    h1, h2, h3, h4 { letter-spacing: -0.01em; }

    .hw-hero {
        padding: 1.6rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;
        background: linear-gradient(135deg, rgba(245,166,35,0.18), rgba(245,166,35,0.04));
        border: 1px solid rgba(245,166,35,0.35);
    }
    .hw-hero h1 { margin: 0 0 0.35rem 0; font-size: 2.1rem; }
    .hw-hero p  { margin: 0; font-size: 1.05rem; opacity: 0.85; max-width: 46rem; }

    .hw-status {
        border-radius: 12px; padding: 0.9rem 1rem; height: 100%;
        border-left: 5px solid var(--hw-c); background: color-mix(in srgb, var(--hw-c) 12%, transparent);
    }
    .hw-status b   { display: block; font-size: 1rem; margin-bottom: 0.3rem; }
    .hw-status span{ font-size: 0.9rem; opacity: 0.85; line-height: 1.4; }

    .hw-class td, .hw-class th { padding: 0.45rem 0.7rem; }
    .hw-dot { display:inline-block; width:0.7rem; height:0.7rem; border-radius:50%;
              margin-right:0.45rem; vertical-align:middle; }
    .hw-footer { opacity: 0.6; font-size: 0.85rem; text-align: center; padding-top: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page(APP_DIR / "home_page.py", title="Overview", icon=":material/home:", default=True),
    st.Page(APP_DIR / "pages" / "1_Image_Detection.py", title="Image",
            icon=":material/photo_camera:", url_path="Image_Detection"),
    st.Page(APP_DIR / "pages" / "2_Video_Detection.py", title="Video",
            icon=":material/movie:", url_path="Video_Detection"),
    st.Page(APP_DIR / "pages" / "3_Realtime_Detection.py", title="Realtime",
            icon=":material/videocam:", url_path="Realtime_Detection"),
]

st.navigation(pages, position="top").run()
