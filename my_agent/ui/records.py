import streamlit as st
import pandas as pd

def display_value(value):
    if value is None or value == "":
        return "Not available"
    if isinstance(value, list):
        return ", ".join(str(x) for x in value if x is not None) or "Not available"
    return str(value)

def render_fields(data, fields):
    for key, label in fields.items():
        st.markdown(f'**{label}:** {display_value(data.get(key))}')

def render_cards(items, title_key, fields, url_key="url"):
    st.caption(f"{len(items)} records displayed")
    if not items:
        st.info("No matching records found.")
    for item in items:
        with st.container(border=True):
            st.markdown("### " + display_value(item.get(title_key)))
            render_fields(item, fields)
            url = item.get(url_key)
            if url and str(url).startswith(("https://", "http://")):
                st.link_button("View source", url)

def render_record_table(items, fields):
    st.caption(f'{len(items)} records displayed')
    if not items:
        st.info('No matching records found.')
        return
    rows = [{label: display_value(item.get(key)) for key, label in fields.items()} for item in items]
    for row, item in zip(rows, items):
        url = item.get('url')
        row['Source'] = url if isinstance(url, str) and url.startswith(('https://', 'http://')) else None
    st.dataframe(rows, hide_index=True, width='stretch', column_config={'Source': st.column_config.LinkColumn('Source', display_text='View source')})

def render_records(data):
    if data.get("status") == "error":
        st.warning("Records are temporarily unavailable. Please try again.")
        return
    if "info" in data:
        render_federal_bill(data)
    elif "bills" in data:
        render_record_table(data["bills"], {"title": "Title", "identifier": "Bill", "session": "Session", "latest_action": "Latest action", "latest_action_date": "Action date"})
    elif "legislators" in data:
        render_record_table(data["legislators"], {"name": "Name", "party": "Party", "title": "Office", "district": "District"})
    elif "results" in data:
        render_cards(data["results"], "title", {"type": "Document type", "publication_date": "Published", "agency_names": "Agencies", "document_number": "Document number", "abstract": "Summary"}, "html_url")
    elif "packages" in data:
        render_govinfo(data)
    elif "finances" in data:
        render_finances(data)
    else:
        st.info("No structured records available.")

def render_federal_bill(data):
    info = data.get("info") or {}
    if info.get("status") != "success":
        st.warning("Legislation could not be retrieved.")
        return
    with st.container(border=True):
        st.markdown("### " + display_value(info.get("title")))
        a, b = st.columns(2)
        a.metric("Introduced", display_value(info.get("introduced")))
        b.metric("Chamber", display_value(info.get("chamber")))
        render_fields(info, {"sponsors": "Sponsors"})
        action = info.get("latest_action") or {}
        render_fields(action, {"actionDate": "Latest action date", "text": "Latest action"})
    text = data.get("text") or {}
    if text.get("status") == "success":
        with st.expander("Legislative Text", expanded=False):
            st.caption("Version: " + display_value(text.get("version")))
            st.write(text.get("text") or "")
            if text.get("truncated"):
                st.caption("This is an excerpt, not the complete legislative text.")
    elif text:
        st.info("Legislative text is unavailable.")

def render_govinfo(data):
    from urllib.parse import quote
    packages = data.get('packages') or []
    a, b = st.columns(2)
    a.metric('Matching documents', display_value(data.get('count')))
    b.metric('Documents displayed', len(packages))
    st.caption('Collection: ' + display_value(data.get('collection')))
    rows = []
    for item in packages:
        pid = item.get('package_id')
        rows.append({'Document ID': pid, 'Last modified (UTC)': str(item.get('last_modified') or 'Not available')[:10], 'Source': 'https://www.govinfo.gov/app/details/' + quote(str(pid), safe='') if pid else None})
    if rows:
        st.dataframe(rows, hide_index=True, width='stretch', column_config={'Source': st.column_config.LinkColumn('Source', display_text='View document')})
    else:
        st.info('No documents returned.')

def render_finances(data):
    search = data.get("search") or {}
    if search.get("status") != "success":
        st.warning("Campaign finance records are unavailable.")
        return
    candidates = {c.get("candidate_id"): c for c in search.get("candidates", [])}
    if not data.get("finances"):
        st.info("No campaign finance records returned.")
    for finance in data.get("finances", []):
        if finance.get("status") != "success":
            st.warning("Some campaign finance records could not be retrieved.")
            continue
        cid = finance.get("candidate_id")
        candidate = candidates.get(cid, {})
        with st.container(border=True):
            st.markdown("### " + display_value(candidate.get("name") or cid))
            st.caption(" | ".join(str(x) for x in [candidate.get("office"), candidate.get("state"), candidate.get("party"), cid] if x))
            cycles = finance.get("cycles") or []
            if not cycles:
                st.info("No financial totals available.")
                continue
            df = pd.DataFrame(cycles).rename(columns={"cycle": "Cycle", "total_raised": "Raised", "total_spent": "Spent", "cash_on_hand": "Cash on hand", "coverage_end_date": "Reporting date"})
            df = df.drop_duplicates()
            for col in ["Raised", "Spent", "Cash on hand"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            st.dataframe(df, hide_index=True, width="stretch", column_config={col: st.column_config.NumberColumn(col, format="dollar") for col in ["Raised", "Spent", "Cash on hand"]})
            chart = df.dropna(subset=["Cycle"]).copy()
            chart = chart[~chart["Cycle"].duplicated(keep=False)]
            chart = chart.dropna(subset=["Raised", "Spent"])
            if not chart.empty:
                chart["Cycle"] = chart["Cycle"].astype(int).astype(str)
                st.bar_chart(chart.sort_values("Cycle"), x="Cycle", y=["Raised", "Spent"], color=["#10243A", "#C4A46C"], stack=False, height=300)
            st.caption("Amounts in USD. Missing values are not zero. Ambiguous or incomplete cycles are excluded from the chart.")
