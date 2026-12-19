from pathlib import Path
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

def apply_theme():
    css = (ASSETS_DIR / "theme.css").read_text(encoding="utf-8-sig")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def render_header():
    st.markdown("""
    <div class="cb-header">
        <div class="cb-eyebrow">NONPARTISAN CIVIC INTELLIGENCE</div>
        <div class="cb-brand">CIVIC BRIEF</div>
        <div class="cb-tagline">Understand your government.</div>
        <div class="cb-description">Explore elected officials, public statements, legislation and official records.</div>
    </div>
    """, unsafe_allow_html=True)

def render_footer():
    st.markdown("""
    <footer class="cb-footer">
        <div class="cb-footer-brand">CIVIC BRIEF</div>
        <div class="cb-footer-values">Nonpartisan. Evidence-based. Transparent.</div>
        <div class="cb-footer-notice">For informational purposes. Civic Brief does not endorse candidates or recommend voting choices. Confirm election information with official authorities.</div>
        <div class="cb-footer-links"><a href="https://www.usa.gov/state-election-office" target="_blank" rel="noopener noreferrer">Official Election Resources</a> &nbsp; | &nbsp; <a href="?admin=1">Admin</a></div>
    </footer>
    """, unsafe_allow_html=True)
