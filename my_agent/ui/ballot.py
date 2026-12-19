import streamlit as st
from html import escape

def render_directory_header(data, location):
    reps = data.get("current_representatives") or []
    federal = sum(r.get("source") == "Congress.gov" for r in reps)
    state = sum(r.get("source") == "Open States" for r in reps)
    safe_location = escape(location or data.get("state") or "United States")
    st.markdown(f"""<div class="cb-directory-hero"><div class="cb-directory-eyebrow">CIVIC DIRECTORY</div><div class="cb-directory-title">Your Government</div><div class="cb-directory-location">{safe_location}</div><div class="cb-directory-description">Discover the public officials who serve your community.</div></div>""", unsafe_allow_html=True)
    columns = st.columns(4)
    for col, label, value in zip(columns, ("Federal", "State", "County", "City"), (federal, state, "—", "—")):
        with col:
            st.markdown(f"""<div class="cb-directory-stat"><div class="cb-directory-stat-label">{label}</div><div class="cb-directory-stat-value">{value}</div><div class="cb-directory-stat-caption">{"Officials found" if isinstance(value, int) else "Not available"}</div></div>""", unsafe_allow_html=True)

def render_official_group(reps, chamber, heading, description, render_person):
    group = [r for r in reps if r.get("chamber") == chamber]
    priority = {"Governor": 0, "Lieutenant Governor": 1, "Attorney General": 2, "Secretary Of State": 3}
    group.sort(key=lambda r: (priority.get(r.get("office"), 99), str(r.get("district") or "").zfill(8), r.get("name") or ""))
    st.markdown(f"""<div class="cb-directory-section"><div class="cb-directory-section-title">{escape(heading)} <span>{len(group)}</span></div><div class="cb-directory-section-description">{escape(description)}</div></div>""", unsafe_allow_html=True)
    if not group:
        st.caption("No official records are currently available for this category.")
        return
    for i, rep in enumerate(group):
        subtitle = " · ".join(str(v) for v in (rep.get("office"), rep.get("source")) if v)
        render_person(rep["name"], rep.get("party"), subtitle, rep.get("url"), rep.get("research_query"), f"directory_{chamber}_{i}")
