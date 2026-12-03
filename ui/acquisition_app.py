"""Hardware-optional workspace: python -m streamlit run ui/acquisition_app.py."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from ui.acquisition import PAGES, acquisition_label, render_acquisition


def main():
    st.set_page_config(page_title="TWSS | Acquisition", layout="wide")
    st.markdown("""
    <style>
      .stApp { background: #f5f8fc; }
      [data-testid="stMainBlockContainer"] { padding-top: 2.4rem; max-width: 1440px; }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stSidebar"] { background: #edf3f9; border-right: 1px solid #d9e3ee; }
      h1, h2, h3 { color: #163349; }
      h1 { font-size: clamp(1.9rem, 3vw, 2.65rem); letter-spacing: -0.03em; }
      [data-testid="stMetric"] { background: white; padding: 14px; border-radius: 10px; border: 1px solid #dde5eb; }
    </style>
    """, unsafe_allow_html=True)
    st.sidebar.title("TWSS")
    st.sidebar.caption("EEG acquisition")
    page = st.sidebar.radio("Acquisition menus", PAGES, format_func=acquisition_label,
                            label_visibility="collapsed", key="acquisition_navigation")
    render_acquisition(page)


if __name__ == "__main__":
    main()
