import streamlit as st

def render_service_diagnostics(status):
    providers = [
        ("Groq", "Artificial Intelligence", "groq_configured"),
        ("Gemini", "Artificial Intelligence", "gemini_configured"),
        ("Hugging Face", "Artificial Intelligence", "hf_configured"),
        ("Google Civic", "Election Information", "civic_api_configured"),
        ("Congress.gov", "Federal Legislation", "congress_configured"),
        ("Open States", "State Legislation", "openstates_configured"),
        ("FEC", "Campaign Finance", "fec_configured"),
        ("GovInfo", "Government Publications", "govinfo_configured"),
        ("Digital Democracy", "Public Statements", "digital_democracy_configured"),
        ("Translation", "Language Services", "translate_configured"),
    ]
    configured = sum(bool(status.get(key)) for _, _, key in providers)
    st.markdown("## System Health")
    a, b, c = st.columns(3)
    a.metric("Tracked services", len(providers))
    b.metric("Configured", configured)
    c.metric("Not configured", len(providers) - configured)
    st.caption("Configuration status only. Live connectivity has not been verified.")
    st.markdown("### Service Configuration")
    rows = [{"Service": name, "Category": category, "Configuration": "Configured" if status.get(key) else "Not configured"} for name, category, key in providers]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.markdown("### AI Processing")
    chain = []
    if status.get("groq_configured"):
        chain.append("Groq")
    if status.get("gemini_configured"):
        chain.append("Gemini")
    if status.get("hf_configured"):
        chain.append("Hugging Face")
    chain.append("Local Extractive")
    st.write("Configured processing options: " + " | ".join(chain))
    st.caption("Gemini model: " + str(status.get("model") or "Not reported"))
    st.caption("Translation provider: " + str(status.get("translate_provider") or "Not configured"))

def render_admin_access(status):
    import os
    import hmac
    import time
    from dotenv import load_dotenv
    load_dotenv()
    password = os.getenv("ADMIN_PASSWORD", "")
    st.markdown("## Administration Center")
    if not password:
        st.warning("Administrative access is unavailable.")
        return
    if not st.session_state.get("cb_admin_authenticated", False):
        st.caption("Restricted access for authorized administrators.")
        if time.monotonic() < st.session_state.get("cb_admin_retry_after", 0):
            st.warning("Please wait 30 seconds before trying again.")
            return
        with st.form("cb_admin_login", clear_on_submit=True):
            entered = st.text_input("Administrator Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary")
        if submitted:
            if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
                st.session_state["cb_admin_authenticated"] = True
                st.session_state["cb_admin_attempts"] = 0
                st.rerun()
            else:
                attempts = st.session_state.get("cb_admin_attempts", 0) + 1
                st.session_state["cb_admin_attempts"] = attempts
                if attempts >= 5:
                    st.session_state["cb_admin_retry_after"] = time.monotonic() + 30
                    st.session_state["cb_admin_attempts"] = 0
                st.error("Invalid password.")
        return
    if st.button("Sign Out", key="cb_admin_logout"):
        st.session_state["cb_admin_authenticated"] = False
        st.rerun()
    render_service_diagnostics(status)
