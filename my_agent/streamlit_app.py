from __future__ import annotations

from typing import Any

import streamlit as st
from pydantic import ValidationError

from schemas import (
    BallotQuery,
    CandidateQuery,
    ComparisonRequest,
    CurrentEventViewsQuery,
    SpeechSummarizeRequest,
    TranslationRequest,
)
from service import AsyncLoopRunner, CivicService, ServiceError

st.set_page_config(
    page_title="CivicBrief — Non-Partisan Civic Research",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_resource
def get_runtime() -> tuple[AsyncLoopRunner, CivicService]:
    runner = AsyncLoopRunner()
    service = CivicService()
    runner.run(service.startup())
    return runner, service


runner, service = get_runtime()


def run_async(coro: Any, timeout: float = 180.0) -> Any:
    return runner.run(coro, timeout=timeout)


def _maybe_translate(text: str, lang: str) -> str:
    if not text or lang == "en":
        return text
    try:
        res = run_async(service.translate_text(TranslationRequest(text=text, language=lang)))
        return res.get("text", text)
    except ServiceError:
        return text


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for src in sources:
            title = src.get("title") or "Source"
            url = src.get("url") or ""
            date = f" ({src['date']})" if src.get("date") else ""
            if url:
                st.markdown(f"- [{title}]({url}){date}")
            else:
                st.markdown(f"- {title}{date}")


def _render_attributed_items(title: str, items: list[dict[str, Any]], lang: str = "en") -> None:
    if not items:
        return
    st.markdown(f"**{title}**")
    for item in items:
        stmt = _maybe_translate(item.get("statement", ""), lang)
        attr = _maybe_translate(item.get("attribution", ""), lang)
        kind = item.get("kind", "")
        url = item.get("source_url")
        badge = f"`{kind}` " if kind else ""
        link = f" ([source]({url}))" if url else ""
        st.markdown(f"- {badge}{stmt} — *{attr}*{link}")


def _render_official_records(records: list[dict[str, Any]]) -> None:
    with st.expander("Official Registry Matches (FEC / Congress.gov / Open States)", expanded=False):
        for src in records:
            st.markdown(f"**{src.get('source')}**: `{src.get('status')}`")
            matches = src.get("matches") or []
            for m in matches:
                url = m.get("url")
                label = m.get("name") or m.get("candidate_id") or m.get("bioguide_id") or "Record"
                extra = {k: v for k, v in m.items() if k not in {"name", "url"} and v}
                if url:
                    st.markdown(f"  - [{label}]({url}) — `{extra}`")
                else:
                    st.markdown(f"  - {label} — `{extra}`")


def _render_candidate_report(data: dict[str, Any], lang: str = "en") -> None:
    st.caption(data.get("notice", ""))
    report = data.get("report")
    if report:
        if report.get("identity_note"):
            st.info(_maybe_translate(report["identity_note"], lang))
        _render_attributed_items("Background & Public Service", report.get("background", []), lang)
        _render_attributed_items("Policy Proposals", report.get("policies", []), lang)
        _render_attributed_items("Current Event Views", report.get("current_event_views", []), lang)
        _render_attributed_items("Public Record & Finance", report.get("public_record", []), lang)
        if report.get("feasibility_and_authority"):
            st.markdown("**Authority & Feasibility Notes**")
            for note in report["feasibility_and_authority"]:
                st.markdown(f"- {_maybe_translate(note, lang)}")
        if report.get("missing_evidence"):
            st.markdown("**Missing Evidence**")
            for gap in report["missing_evidence"]:
                st.markdown(f"- {_maybe_translate(gap, lang)}")
        _render_sources(report.get("sources", []))
    _render_official_records(data.get("records", []))


# --- Sidebar ---
status = service.health()
with st.sidebar:
    st.title("CivicBrief")
    st.caption("Non-partisan speech, current-event, comparison & ballot research.")
    st.markdown("**Configured Services**")
    st.markdown(
        f"- Gemini AI: {'✅' if status['gemini_configured'] else '❌ Missing `GOOGLE_API_KEY`'}\n"
        f"- Ballot Lookup: {'✅' if status['civic_api_configured'] else '❌ Missing `CIVIC_API_KEY`'}\n"
        f"- FEC / Congress / OpenStates: "
        f"{'✅' if (status['fec_configured'] or status['congress_configured'] or status['openstates_configured']) else '⚠️ Optional keys unset'}\n"
        f"- Cloud Translate: {'✅' if status['translate_configured'] else '⚪ Optional'}"
    )

    lang_options = {"English": "en", "Español": "es", "Français": "fr", "中文": "zh", "العربية": "ar"}
    selected_lang_label = st.selectbox(
        "Report Language",
        options=list(lang_options.keys()),
        disabled=not status["translate_configured"],
        help="Requires GOOGLE_CLOUD_PROJECT and Cloud Translation credentials.",
    )
    active_lang = lang_options[selected_lang_label] if status["translate_configured"] else "en"

    st.divider()
    st.caption(
        "Neutrality notice: Outputs summarize retrieved sources and official registries. "
        "They do not verify ballot eligibility or recommend voting choices."
    )

st.session_state.setdefault("compare_pool", [])
st.session_state.setdefault("ballot_result", None)
st.session_state.setdefault("ballot_research_result", None)

st.title("🏛️ CivicBrief")
tab_ballot, tab_speech, tab_views, tab_compare = st.tabs(
    ["🗳️ My Ballot", "🎙️ Speech Summarizer", "📰 Current Event Views", "⚖️ Compare Politicians"]
)

# --- Tab 1: My Ballot ---
with tab_ballot:
    st.subheader("Find Politicians & Measures on Your Ballot")
    st.caption("Addresses are hashed in RAM for short-term caching and never written to disk.")
    with st.form("ballot_form"):
        col1, col2 = st.columns([3, 1])
        address = col1.text_input("Residential Street Address", placeholder="1600 Pennsylvania Ave NW, Washington, DC 20500")
        election_id = col2.text_input("Election ID (optional)", placeholder="e.g. 2000")
        ballot_submitted = st.form_submit_button("Look Up Ballot", type="primary")

    if ballot_submitted:
        try:
            q = BallotQuery(address=address.strip(), election_id=election_id.strip() or None)
            with st.spinner("Fetching ballot contests..."):
                st.session_state["ballot_result"] = run_async(service.ballot_lookup(q))
                st.session_state["ballot_research_result"] = None
        except ValidationError as exc:
            st.warning(exc.errors()[0]["msg"])
        except ServiceError as exc:
            st.error(exc.detail)

    ballot_data = st.session_state.get("ballot_result")
    if ballot_data:
        election = ballot_data.get("election") or {}
        if election:
            st.markdown(f"### {election.get('name', 'Election')} ({election.get('electionDay', '')})")
        st.info(
            f"{ballot_data.get('notice', '')} Official election office: {ballot_data.get('official_url')}"
        )

        contests = ballot_data.get("candidate_contests") or []
        if contests:
            for ci, contest in enumerate(contests):
                district = f" — {contest['district']}" if contest.get("district") else ""
                with st.expander(f"{contest.get('office', 'Contest')}{district}", expanded=True):
                    for ki, cand in enumerate(contest.get("candidates", [])):
                        c1, c2, c3 = st.columns([3, 1, 1])
                        party = f" ({cand['party']})" if cand.get("party") else ""
                        c1.markdown(f"**{cand['name']}**{party}")
                        if cand.get("candidate_url"):
                            c1.caption(cand["candidate_url"])
                        rq = cand.get("research_query")
                        if rq and c2.button("Research", key=f"res_{ci}_{ki}"):
                            with st.spinner(f"Researching {cand['name']}..."):
                                st.session_state["ballot_research_result"] = run_async(
                                    service.research_candidate(CandidateQuery(**rq))
                                )
                        if rq and c3.button("+ Compare", key=f"cmp_{ci}_{ki}"):
                            pool = st.session_state["compare_pool"]
                            if len(pool) >= 4:
                                st.warning("Comparison pool holds up to 4 politicians.")
                            elif not any(p["name"].casefold() == rq["name"].casefold() for p in pool):
                                idx = len(pool)
                                pool.append(rq)
                                st.session_state[f"cmp_name_{idx}"] = rq.get("name", "")
                                st.session_state[f"cmp_state_{idx}"] = rq.get("state", "")
                                st.session_state[f"cmp_office_{idx}"] = rq.get("office", "")
                                st.session_state[f"cmp_cycle_{idx}"] = (
                                    str(rq["cycle"]) if rq.get("cycle") else ""
                                )
                                st.success(f"Added {rq['name']} to Compare tab.")

        referendums = ballot_data.get("referendums") or []
        if referendums:
            st.markdown("### Ballot Measures & Referendums")
            for ref in referendums:
                with st.expander(ref.get("title") or "Ballot Measure"):
                    if ref.get("subtitle"):
                        st.markdown(f"*{ref['subtitle']}*")
                    if ref.get("text"):
                        st.write(ref["text"])
                    if ref.get("pro_statement"):
                        st.markdown(f"**Pro:** {ref['pro_statement']}")
                    if ref.get("con_statement"):
                        st.markdown(f"**Con:** {ref['con_statement']}")
                    if ref.get("url"):
                        st.markdown(f"[Official measure link]({ref['url']})")

    if st.session_state.get("ballot_research_result"):
        st.divider()
        br = st.session_state["ballot_research_result"]
        st.markdown(f"### Candidate Brief: {br['candidate']['name']}")
        _render_candidate_report(br, active_lang)

# --- Tab 2: Speech Summarizer ---
with tab_speech:
    st.subheader("Summarize a Political Speech")
    input_mode = st.radio("Input Source", ["Paste Transcript", "Public Speech URL"], horizontal=True)
    with st.form("speech_form"):
        if input_mode == "Paste Transcript":
            speech_text = st.text_area("Speech Transcript", height=220, placeholder="Paste full or partial speech transcript...")
            speech_url = None
        else:
            speech_url = st.text_input("Public Speech URL", placeholder="https://...")
            speech_text = None
        mc1, mc2, mc3 = st.columns(3)
        speaker = mc1.text_input("Speaker (optional)")
        speech_title = mc2.text_input("Title / Event (optional)")
        speech_date = mc3.text_input("Date (optional)", placeholder="YYYY-MM-DD")
        verify_claims = st.checkbox("Verify factual claims with Google Search", value=False)
        speech_submitted = st.form_submit_button("Summarize Speech", type="primary")

    if speech_submitted:
        try:
            req = SpeechSummarizeRequest(
                text=speech_text.strip() if speech_text else None,
                speech_url=speech_url.strip() if speech_url else None,
                speaker=speaker.strip() or None,
                title=speech_title.strip() or None,
                date=speech_date.strip() or None,
                verify_claims=verify_claims,
            )
            with st.spinner("Analyzing speech..."):
                res = run_async(service.summarize_speech(req))
            summary = res["summary"]
            st.markdown("### Overview")
            st.write(_maybe_translate(summary.get("overview", ""), active_lang))

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Main Themes**")
                for t in summary.get("main_themes", []):
                    st.markdown(f"- {_maybe_translate(t, active_lang)}")
            with c2:
                st.markdown("**Policy Proposals**")
                for p in summary.get("policy_proposals", []):
                    st.markdown(f"- {_maybe_translate(p, active_lang)}")

            if summary.get("claims_and_quotes"):
                st.markdown("### Key Claims & Quotes")
                for item in summary["claims_and_quotes"]:
                    st.markdown(f"- `{item['kind']}` **{_maybe_translate(item['claim'], active_lang)}**")
                    if item.get("quote"):
                        st.caption(f"Quote: “{item['quote']}”")
                    if item.get("verification_context"):
                        ctx = _maybe_translate(item["verification_context"], active_lang)
                        url = f" ([source]({item['source_url']}))" if item.get("source_url") else ""
                        st.markdown(f"  - Context: {ctx}{url}")

            if summary.get("omissions_and_caveats"):
                st.markdown("**Omissions & Caveats**")
                for o in summary["omissions_and_caveats"]:
                    st.markdown(f"- {_maybe_translate(o, active_lang)}")

            _render_sources(summary.get("sources", []))
        except ValidationError as exc:
            st.warning(exc.errors()[0]["msg"])
        except ServiceError as exc:
            st.error(exc.detail)

# --- Tab 3: Current Event Views ---
with tab_views:
    st.subheader("Politician Views on Current Events")
    with st.form("views_form"):
        vc1, vc2 = st.columns(2)
        politician = vc1.text_input("Politician Name", placeholder="e.g. Bernie Sanders")
        topic = vc2.text_input("Current Event or Policy Topic", placeholder="e.g. AI regulation, tariffs, clean energy")
        vc3, vc4, vc5 = st.columns(3)
        v_state = vc3.text_input("State (optional, 2 letters)", max_chars=2, placeholder="VT")
        v_cycle = vc4.text_input("Election Cycle (optional)", placeholder="2026")
        v_office = vc5.text_input("Office (optional)", placeholder="U.S. Senate")
        views_submitted = st.form_submit_button("Summarize Views", type="primary")

    if views_submitted:
        try:
            q = CurrentEventViewsQuery(
                politician=politician.strip(),
                topic=topic.strip(),
                state=v_state.strip().upper() or None,
                cycle=int(v_cycle.strip()) if v_cycle.strip() else None,
                office=v_office.strip() or None,
            )
            with st.spinner("Gathering grounded statements and records..."):
                res = run_async(service.current_event_views(q))
            views = res["views"]
            st.caption(res.get("notice", ""))
            st.markdown(f"### {views['politician']} on {views['topic']}")
            st.write(_maybe_translate(views.get("summary", ""), active_lang))
            _render_attributed_items("Dated Positions & Quotes", views.get("dated_positions", []), active_lang)
            if views.get("stance_shifts_or_nuance"):
                st.markdown("**Stance Shifts & Nuance**")
                for s in views["stance_shifts_or_nuance"]:
                    st.markdown(f"- {_maybe_translate(s, active_lang)}")
            _render_attributed_items("Related Legislative / Official Actions", views.get("related_actions", []), active_lang)
            if views.get("missing_evidence"):
                st.markdown("**Missing Evidence**")
                for m in views["missing_evidence"]:
                    st.markdown(f"- {_maybe_translate(m, active_lang)}")
            _render_sources(views.get("sources", []))
            _render_official_records(res.get("records", []))
        except (ValidationError, ValueError) as exc:
            st.warning(str(exc))
        except ServiceError as exc:
            st.error(exc.detail)

# --- Tab 4: Compare Politicians ---
with tab_compare:
    st.subheader("Compare Politicians Side-by-Side")
    pool = st.session_state["compare_pool"]
    if pool:
        st.caption("Pre-loaded from My Ballot:")
        pcols = st.columns(len(pool) + 1)
        for idx, p in enumerate(pool):
            pcols[idx].info(f"{p['name']} ({p.get('state', '')} {p.get('office', '')})")
        if pcols[-1].button("Clear Ballot Pool"):
            st.session_state["compare_pool"] = []
            for idx in range(4):
                for prefix in ("cmp_name_", "cmp_state_", "cmp_office_", "cmp_cycle_"):
                    st.session_state.pop(f"{prefix}{idx}", None)
            st.rerun()

    num_cands = st.number_input("Number of politicians to compare", min_value=2, max_value=4, value=max(2, min(4, len(pool) or 2)))
    with st.form("compare_form"):
        cand_inputs: list[dict[str, Any]] = []
        cols = st.columns(int(num_cands))
        for i, col in enumerate(cols):
            preset = pool[i] if i < len(pool) else {}
            with col:
                st.markdown(f"**Politician {i + 1}**")
                cname = st.text_input("Name", value=preset.get("name", ""), key=f"cmp_name_{i}")
                cstate = st.text_input("State (opt)", value=preset.get("state", ""), max_chars=2, key=f"cmp_state_{i}")
                coffice = st.text_input("Office (opt)", value=preset.get("office", ""), key=f"cmp_office_{i}")
                ccycle = st.text_input("Cycle (opt)", value=str(preset.get("cycle", "")) if preset.get("cycle") else "", key=f"cmp_cycle_{i}")
                cand_inputs.append({"name": cname, "state": cstate, "office": coffice, "cycle": ccycle})

        topics_raw = st.text_input("Focus Topics (comma-separated, optional)", placeholder="economy, healthcare, immigration")
        same_contest = st.checkbox("Require same contest (state, office, cycle)", value=False)
        cmp_submitted = st.form_submit_button("Compare Politicians", type="primary")

    if cmp_submitted:
        try:
            candidates = [
                CandidateQuery(
                    name=c["name"].strip(),
                    state=c["state"].strip().upper() or None,
                    office=c["office"].strip() or None,
                    cycle=int(c["cycle"].strip()) if c["cycle"].strip() else None,
                )
                for c in cand_inputs
            ]
            topics = [t.strip() for t in topics_raw.split(",") if t.strip()]
            req = ComparisonRequest(
                candidates=candidates,
                topics=topics,
                same_contest_only=same_contest,
            )
            with st.spinner("Researching candidates concurrently and synthesizing comparison..."):
                res = run_async(service.compare_politicians(req))

            comp = res.get("comparison")
            if comp:
                st.markdown("### Side-by-Side Comparison")
                st.write(_maybe_translate(comp.get("overview", ""), active_lang))
                if comp.get("shared_positions"):
                    st.markdown("**Shared Positions**")
                    for sp in comp["shared_positions"]:
                        st.markdown(f"- {_maybe_translate(sp, active_lang)}")

                for row in comp.get("issue_comparisons", []):
                    with st.expander(f"Issue: {row['issue']}", expanded=True):
                        p_cols = st.columns(len(row.get("positions", [])) or 1)
                        for pcol, pos in zip(p_cols, row.get("positions", [])):
                            with pcol:
                                st.markdown(f"**{pos['politician']}**")
                                st.write(_maybe_translate(pos["position"], active_lang))
                                for u in pos.get("source_urls", []):
                                    st.markdown(f"[source]({u})")
                        st.markdown(f"**Key differences:** {_maybe_translate(row.get('key_differences', ''), active_lang)}")
                        if row.get("evidence_gaps"):
                            st.caption(f"Evidence gaps: {_maybe_translate(row['evidence_gaps'], active_lang)}")

                if comp.get("record_contrasts"):
                    st.markdown("**Record Contrasts**")
                    for rc in comp["record_contrasts"]:
                        st.markdown(f"- {_maybe_translate(rc, active_lang)}")
                st.caption(comp.get("methodology_note", ""))

            st.markdown("### Individual Grounded Profiles")
            rcols = st.columns(len(res["candidates"]))
            for rcol, cand_res in zip(rcols, res["candidates"]):
                with rcol:
                    st.markdown(f"#### {cand_res['candidate']['name']}")
                    _render_candidate_report(cand_res, active_lang)
        except (ValidationError, ValueError) as exc:
            st.warning(str(exc))
        except ServiceError as exc:
            st.error(exc.detail)
