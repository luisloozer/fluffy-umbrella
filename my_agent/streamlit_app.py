from __future__ import annotations

import concurrent.futures
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from pydantic import ValidationError

from agents import group_speeches_within_24h
from retrieval import STATE_FIPS
from schemas import (
    BallotQuery,
    BroadSpeechSummaryRequest,
    CandidateQuery,
    ChatTurn,
    CivicAssistantRequest,
    ComparisonRequest,
    CurrentEventViewsQuery,
    FederalBillQuery,
    FederalRegisterQuery,
    GovInfoQuery,
    SpeechCandidateItem,
    SpeechSearchRequest,
    SpeechSummarizeRequest,
    StateBillsQuery,
)
from service import AsyncLoopRunner, CivicService, ServiceError

st.set_page_config(
    page_title="CivicBrief 2 — Non-Partisan Civic Research",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_resource
def get_runtime(runtime_version: str = "2026-12-18-v15") -> tuple[AsyncLoopRunner, CivicService]:
    runner = AsyncLoopRunner()
    service = CivicService()
    runner.run(service.startup())
    return runner, service


runner, service = get_runtime()


def run_async(coro: Any, timeout: float = 180.0, *, tag: str | None = None) -> Any:
    if tag is not None:
        try:
            return runner.run(coro, timeout=timeout, tag=tag)
        except TypeError:
            return runner.run(coro, timeout=timeout)
    return runner.run(coro, timeout=timeout)


def cancel_tasks(tag: str | None = None) -> int:
    if hasattr(runner, "cancel"):
        return int(runner.cancel(tag=tag))
    return 0


_SKIP_TRANSLATE_KEYS = {
    "url",
    "source_url",
    "source_urls",
    "candidate_url",
    "kind",
    "date",
    "source_type",
    "bioguide_id",
    "candidate_id",
    "id",
    "state",
    "cycle",
    "politician",
    "speaker",
}


def _collect_strings(obj: Any, out: list[str], key: str | None = None) -> None:
    if key in _SKIP_TRANSLATE_KEYS:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s and not s.startswith(("http://", "https://")):
            out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out, key=key)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_strings(v, out, key=k)


def _apply_translations(obj: Any, mapping: dict[str, str], key: str | None = None) -> Any:
    if key in _SKIP_TRANSLATE_KEYS:
        return obj
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    if isinstance(obj, list):
        return [_apply_translations(item, mapping, key=key) for item in obj]
    if isinstance(obj, dict):
        return {k: _apply_translations(v, mapping, key=k) for k, v in obj.items()}
    return obj


def _translate_payload(payload: Any, lang: str) -> Any:
    """Batch-translate all display strings in a report payload in a single cached call."""
    if not payload or lang == "en":
        return payload
    texts: list[str] = []
    _collect_strings(payload, texts)
    if not texts:
        return payload
    unique = list(dict.fromkeys(texts))
    try:
        res = run_async(service.translate_batch(unique, lang))
        mapping = dict(zip(unique, res.get("translations", unique)))
        return _apply_translations(payload, mapping)
    except ServiceError:
        return payload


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


def _render_attributed_items(title: str, items: list[dict[str, Any]]) -> None:
    if not items:
        return
    st.markdown(f"**{title}**")
    for item in items:
        stmt = item.get("statement", "")
        attr = item.get("attribution", "")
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
    report = _translate_payload(data.get("report"), lang)
    if report:
        if report.get("identity_note"):
            st.info(report["identity_note"])
        _render_attributed_items("Background & Public Service", report.get("background", []))
        _render_attributed_items("Policy Proposals", report.get("policies", []))
        _render_attributed_items("Current Event Views", report.get("current_event_views", []))
        _render_attributed_items("Public Record & Finance", report.get("public_record", []))
        if report.get("feasibility_and_authority"):
            st.markdown("**Authority & Feasibility Notes**")
            for note in report["feasibility_and_authority"]:
                st.markdown(f"- {note}")
        if report.get("missing_evidence"):
            st.markdown("**Missing Evidence**")
            for gap in report["missing_evidence"]:
                st.markdown(f"- {gap}")
        _render_sources(report.get("sources", []))
    _render_official_records(data.get("records", []))


# --- Sidebar ---
status = service.health()
with st.sidebar:
    st.title("CivicBrief 2")
    st.caption("Non-partisan speech, current-event, comparison, ballot & legislative research.")
    st.markdown("**Configured Services**")
    trans_label = (
        f"✅ ({status['translate_provider']})"
        if status["translate_configured"]
        else "❌ Missing translation credentials"
    )
    summarizer_chain = []
    if status.get("groq_configured"):
        summarizer_chain.append("Groq (Primary)")
    if status.get("gemini_configured"):
        summarizer_chain.append(f"Gemini (`{status['model']}`)")
    if status.get("hf_configured"):
        summarizer_chain.append("HF BART")
    summarizer_chain.append("Local Extractive")
    st.markdown(
        f"- Speech Summarizer: ✅ ({' → '.join(summarizer_chain)})\n"
        f"- Gemini AI (`{status['model']}`): {'✅' if status['gemini_configured'] else '❌ Missing `GOOGLE_API_KEY`'}\n"
        f"- Ballot Lookup: {'✅' if status['civic_api_configured'] else '❌ Missing `CIVIC_API_KEY`'}\n"
        f"- FEC / Congress / OpenStates: "
        f"{'✅' if (status['fec_configured'] or status['congress_configured'] or status['openstates_configured']) else '⚠️ Optional keys unset'}\n"
        f"- GovInfo: {'✅' if status['govinfo_configured'] else '⚠️ Optional `GOVINFO_API_KEY` unset'}\n"
        f"- Digital Democracy: {'✅' if status.get('digital_democracy_configured') else '⚠️ Optional `DIGITAL_DEMOCRACY_API_KEY` unset'}\n"
        f"- Translation: {trans_label}"
    )

    lang_options = {"English": "en", "Español": "es", "Français": "fr", "中文": "zh", "العربية": "ar"}
    selected_lang_label = st.selectbox(
        "Report Language",
        options=list(lang_options.keys()),
        disabled=not status["translate_configured"],
        help="Uses GOOGLE_API_KEY (Gemini + political glossary) by default, Cloud Translation if GOOGLE_CLOUD_PROJECT is set, or free Google/MyMemory translation without an API key.",
    )
    active_lang = lang_options[selected_lang_label] if status["translate_configured"] else "en"
    if active_lang != "en":
        st.caption(
            "Automatic translations may contain errors. For voting dates, deadlines, and rules, "
            "always check official translated materials from your state election office."
        )

    st.divider()
    if st.button("⏹️ Stop All Running Requests", key="sidebar_cancel_all", use_container_width=True):
        stopped = cancel_tasks()
        st.session_state["speech_tab_notice"] = (
            f"Cancelled {stopped} active background request(s)."
            if stopped
            else "Stopped active request."
        )
        st.info(st.session_state["speech_tab_notice"])

    st.divider()
    st.caption(
        "Neutrality notice: Outputs summarize retrieved sources and official registries. "
        "They do not verify ballot eligibility or recommend voting choices."
    )

st.session_state.setdefault("compare_pool", [])
st.session_state.setdefault("ballot_result", None)
st.session_state.setdefault("ballot_research_result", None)
st.session_state.setdefault("speech_candidate", None)
st.session_state.setdefault("discovered_speeches", None)
st.session_state.setdefault("politician_speech_output", None)
st.session_state.setdefault("speech_state_candidates", None)
st.session_state.setdefault("speech_research_result", None)
st.session_state.setdefault("speech_tab_error", None)
st.session_state.setdefault("speech_tab_notice", None)
st.session_state.setdefault("direct_speech_output", None)
st.session_state.setdefault("direct_speech_error", None)
st.session_state.setdefault("specific_speech_output", None)
st.session_state.setdefault("specific_speech_error", None)
st.session_state.setdefault("civic_chat_history", [])

st.title("🏛️ CivicBrief 2")
tab_ballot, tab_speech, tab_specific_speech, tab_views, tab_compare, tab_records = st.tabs(
    [
        "🗳️ My Ballot",
        "🎙️ Broad Speech Summary",
        "📄 Specific Speech",
        "📰 Current Event Views",
        "⚖️ Compare Politicians",
        "📜 Bills, Rules & Records",
    ]
)


def _format_source_badges(urls: list[str]) -> str:
    links: list[str] = []
    seen: set[str] = set()
    for u in urls:
        u_clean = (u or "").strip()
        if not u_clean or u_clean in seen:
            continue
        seen.add(u_clean)
        host = (urlparse(u_clean).hostname or "source").removeprefix("www.")
        if host == "news.google.com":
            host = "news source"
        links.append(f"[{host}]({u_clean})")
    return " · ".join(links[:3])


def _render_speech_summary_output(raw_summary: dict[str, Any], active_lang: str, *, is_broad: bool = False) -> None:
    """Render a political research briefing for a single speech or a Broad Summary across speeches."""
    summary = _translate_payload(raw_summary, active_lang)
    issue_sections = summary.get("issue_sections") or []
    overall_positions = summary.get("overall_positions") or []

    st.markdown("## Executive Overview")
    st.write(summary.get("overview", ""))

    st.markdown("## 1. Views on Current Events")
    if issue_sections:
        for sec in issue_sections:
            st.markdown(f"### {sec.get('heading', 'Policy Area')}")
            if sec.get("subtitle"):
                st.caption(sec["subtitle"])
            thesis = sec.get("thesis") or ""
            if thesis.casefold().startswith("insufficient evidence"):
                st.warning(thesis)
                continue
            st.markdown(f"**Central position:** {thesis}")
            args = sec.get("main_arguments") or []
            if args:
                st.markdown("**Main arguments:**")
                for arg in args:
                    st.markdown(f"- {arg}")
            pols = sec.get("policies_and_legislation") or []
            if pols:
                st.markdown("**Policies, legislation, and proposals:**")
                for pol in pols:
                    st.markdown(f"- {pol}")
            evidence = sec.get("evidence") or []
            if evidence:
                st.markdown("**Evidence from statements:**")
                for ev in evidence:
                    when = f"**{ev['date']}** \u00b7 " if ev.get("date") else ""
                    kind = f" *({ev['source_type']})*" if ev.get("source_type") else ""
                    link = f" [[source]({ev['url']})]" if ev.get("url") else ""
                    st.markdown(f"- {when}{ev.get('source', 'Source')}{kind}: {ev.get('analysis', '')}{link}")
            else:
                badges = _format_source_badges(sec.get("source_urls") or [])
                for ex in sec.get("dated_examples") or []:
                    st.markdown(f"- {ex}")
                if badges:
                    st.caption(f"Sources: {badges}")
    elif summary.get("current_event_views"):
        for view in summary["current_event_views"]:
            st.markdown(f"- {view}")
    else:
        st.info("Insufficient evidence in the retrieved sources to state positions on current events.")

    gaps = summary.get("evidence_gaps") or []
    if gaps:
        with st.expander(f"Categories with insufficient evidence ({len(gaps)})", expanded=False):
            for g in gaps:
                st.markdown(f"- {g}")

    st.markdown("## 2. Overall Summary of Political Positions")
    if overall_positions:
        for idx, pos in enumerate(overall_positions, start=1):
            if ":" in pos:
                label, rest = pos.split(":", 1)
                st.markdown(f"{idx}. **{label.strip()}:** {rest.strip()}")
            else:
                st.markdown(f"{idx}. {pos}")
    if summary.get("philosophy_synthesis"):
        st.write(summary["philosophy_synthesis"])
    if summary.get("attribution_note"):
        st.info(summary["attribution_note"])

    if summary.get("claims_and_quotes"):
        with st.expander(f"Main Claims & Verbatim Quotes ({len(summary['claims_and_quotes'])})", expanded=False):
            for item in summary["claims_and_quotes"]:
                st.markdown(f"- `{item['kind']}` **{item['claim']}**")
                if item.get("quote"):
                    st.caption(f"Quote: \u201c{item['quote']}\u201d")
                if item.get("verification_context"):
                    ctx = item["verification_context"]
                    url = f" ([source]({item['source_url']}))" if item.get("source_url") else ""
                    st.markdown(f"  - Context: {ctx}{url}")

    if is_broad and summary.get("evolution_or_consistency"):
        with st.expander("Consistency & Shifts Across Speeches", expanded=False):
            for item in summary["evolution_or_consistency"]:
                st.markdown(f"- {item}")

    st.markdown("## 3. Research Methodology and Sources")
    if summary.get("methodology"):
        st.write(summary["methodology"])
    source_log = summary.get("source_log") or []
    if source_log:
        st.markdown(f"**Sources consulted ({len(source_log)}):**")
        for e in source_log:
            title = e.get("title") or "Source"
            link = f"[{title}]({e['url']})" if e.get("url") else title
            date = f"**{e['date']}** \u00b7 " if e.get("date") else ""
            kind = f" \u2014 *{e['source_type']}*" if e.get("source_type") else ""
            used = f". {e['how_used']}." if e.get("how_used") else ""
            st.markdown(f"- {date}{link}{kind}{used}")
    if is_broad and summary.get("speeches_covered") and not source_log:
        grouped = group_speeches_within_24h(summary["speeches_covered"])
        st.markdown(f"**Speeches included ({len(summary['speeches_covered'])} across {len(grouped)} time categories, 24h grouped):**")
        for grp in grouped:
            if grp["is_grouped_24h"]:
                st.markdown(f"*{grp['label']}*")
            for sp in grp["speeches"]:
                url = sp.get("url") or ""
                title = sp.get("title", "Speech")
                link_md = f"[{title}]({url})" if url else title
                st.markdown(f"- **{sp.get('date', 'Unknown')}** \u00b7 {link_md}")
    if summary.get("omissions_and_caveats"):
        st.markdown("**Provider notes & caveats:**")
        for o in summary["omissions_and_caveats"]:
            st.markdown(f"- {o}")
    if not source_log:
        _render_sources(summary.get("sources", []))


def _build_metadata_fallback_summary(
    speaker: str,
    speeches: list[dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    """Build a readable summary directly from retrieved speech/essay metadata when AI synthesis fails."""
    highlights: list[str] = []
    sources: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for sp in speeches:
        title = sp.get("title") or "Untitled"
        date = sp.get("date") or "Unknown"
        venue = f" ({sp['venue_or_event']})" if sp.get("venue_or_event") else ""
        snippet = f" — {sp['summary_snippet']}" if sp.get("summary_snippet") else ""
        highlights.append(f"{date}: {title}{venue}{snippet}")
        url = (sp.get("url") or "").strip()
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(
                {
                    "title": title,
                    "url": url,
                    "date": date if date != "Unknown" else None,
                    "source_type": "speech_or_statement",
                }
            )
    return {
        "speaker": speaker,
        "overview": (
            f"Retrieved {len(speeches)} public speeches, remarks, or official releases for {speaker} "
            f"(ordered most recent to oldest). Full AI synthesis was unavailable ({reason}), "
            "so retrieved statements and excerpts are organized below."
        ),
        "speeches_covered": speeches,
        "issue_sections": [],
        "overall_positions": [],
        "attribution_note": (
            f"An important distinction: these items reflect {speaker}'s stated positions and public "
            "releases, not independently established causal explanations."
        ),
        "current_event_views": highlights[:5],
        "main_themes": highlights[:8],
        "policy_proposals": [],
        "evolution_or_consistency": [],
        "claims_and_quotes": [
            {
                "claim": h,
                "kind": "verifiable_fact_claim",
                "quote": None,
                "verification_context": None,
                "source_url": None,
            }
            for h in highlights[:5]
        ],
        "omissions_and_caveats": [
            f"AI synthesis unavailable ({reason}); showing retrieved speech/essay records directly."
        ],
        "sources": sources,
    }


def _format_ui_error(exc: Exception) -> str:
    if isinstance(exc, concurrent.futures.CancelledError):
        return "Request cancelled by user."
    if isinstance(exc, ValidationError):
        errs = exc.errors()
        if errs:
            loc = ".".join(str(p) for p in errs[0].get("loc", []))
            msg = errs[0].get("msg", str(exc))
            return f"{loc}: {msg}" if loc else msg
    if isinstance(exc, TimeoutError):
        return "Request timed out while querying upstream APIs. Please try again."
    return getattr(exc, "detail", None) or str(exc) or type(exc).__name__


def _load_speeches_for_candidate(
    speaker: str,
    *,
    state: str | None = None,
    office: str | None = None,
    topic: str | None = None,
) -> None:
    clean_state = state if state and len(state) == 2 else None
    clean_office = office.strip()[:100] if office and len(office.strip()) >= 2 else None
    clean_topic = topic.strip()[:200] if topic and len(topic.strip()) >= 2 else None
    req = SpeechSearchRequest(
        speaker=speaker,
        state=clean_state,
        office=clean_office,
        topic=clean_topic,
        limit=12,
    )
    discovered = run_async(service.find_speeches(req), tag="speech_broad")
    speeches = discovered.get("speeches") or []
    summary_output: dict[str, Any] | None = None
    if speeches:
        try:
            items = [SpeechCandidateItem(**s) for s in speeches]
            broad_req = BroadSpeechSummaryRequest(
                speaker=speaker,
                state=clean_state,
                office=clean_office,
                topic=clean_topic,
                verify_claims=False,
            )
            res = run_async(service.broad_speech_summary(broad_req, speeches=items), tag="speech_broad")
            summary_output = {"is_broad": True, "summary": res["summary"]}
        except concurrent.futures.CancelledError:
            raise
        except Exception as exc:
            reason = _format_ui_error(exc)
            summary_output = {
                "is_broad": True,
                "summary": _build_metadata_fallback_summary(speaker, speeches, reason),
            }

    st.session_state["speech_candidate"] = {
        "name": speaker,
        "state": clean_state,
        "office": clean_office,
        "topic": clean_topic,
    }
    st.session_state["discovered_speeches"] = discovered
    st.session_state["politician_speech_output"] = summary_output
    st.session_state["specific_speech_output"] = None
    st.session_state["specific_speech_error"] = None
    st.session_state["speech_tab_error"] = None
    st.session_state["speech_tab_notice"] = None


def _render_broad_speech_panel(key_ns: str, active_lang: str) -> None:
    """Render the Broad Summary (paragraph of views + main claims + current-event views) across all speeches."""
    cand = st.session_state.get("speech_candidate") or {}
    discovered = st.session_state.get("discovered_speeches")
    if not cand or not discovered:
        return

    speeches = discovered.get("speeches") or []
    speaker = cand["name"]
    subtitle = " · ".join(p for p in (cand.get("office"), cand.get("state")) if p)
    st.markdown(f"#### Broad Speech & Essay Summary for {speaker}" + (f" ({subtitle})" if subtitle else ""))
    if discovered.get("notes"):
        st.caption(discovered["notes"])

    if not speeches:
        st.warning(
            f"No verified public speeches or essays were found for **{speaker}** across the active APIs "
            "or Google Search. Try entering their name without middle initials/prefixes, clearing the Topic Filter, "
            "or summarizing a transcript/URL directly in the **📄 Specific Speech** tab."
        )
        return

    output = st.session_state.get("politician_speech_output")
    if output:
        _render_speech_summary_output(
            output["summary"], active_lang, is_broad=output.get("is_broad", True)
        )
        st.divider()

    verify_claims = st.checkbox(
        "Verify factual claims with Google Search",
        value=False,
        key=f"verify_broad_{key_ns}",
    )
    st.caption(
        f"Synthesizes across all {len(speeches)} discovered speeches & essays (most recent to oldest). "
        "To select and summarize one individual speech, switch to the **📄 Specific Speech** tab."
    )
    b_col1, b_col2 = st.columns([2, 1])
    if b_col1.button("Regenerate Broad Summary", type="primary", key=f"broad_btn_{key_ns}"):
        try:
            req = BroadSpeechSummaryRequest(
                speaker=speaker,
                state=cand.get("state") if cand.get("state") and len(cand["state"]) == 2 else None,
                office=cand.get("office") or None,
                topic=cand.get("topic") or None,
                verify_claims=verify_claims,
            )
            items = [SpeechCandidateItem(**s) for s in speeches]
            with st.spinner(f"Building Broad Summary across {len(items)} speeches & essays..."):
                res = run_async(service.broad_speech_summary(req, speeches=items), tag="speech_broad")
            st.session_state["politician_speech_output"] = {"is_broad": True, "summary": res["summary"]}
            st.session_state["speech_tab_error"] = None
            st.rerun()
        except concurrent.futures.CancelledError:
            st.session_state["speech_tab_notice"] = "Cancelled broad summary generation."
            st.rerun()
        except Exception as exc:
            reason = _format_ui_error(exc)
            st.warning(f"Broad AI synthesis unavailable ({reason}). Showing retrieved speech/essay records.")
            st.session_state["politician_speech_output"] = {
                "is_broad": True,
                "summary": _build_metadata_fallback_summary(speaker, speeches, reason),
            }
    if b_col2.button("⏹️ Cancel Retrieval", key=f"cancel_broad_panel_{key_ns}"):
        cancel_tasks("speech_broad")
        st.session_state["speech_tab_notice"] = "Stopped speech & essay retrieval."
        st.rerun()


def _render_person_action_row(
    name: str,
    party: str | None,
    subtitle: str | None,
    url: str | None,
    rq: dict[str, Any] | None,
    key_prefix: str,
    *,
    from_ballot: bool = True,
) -> None:
    effective_rq = rq or {"name": name}
    if from_ballot:
        c1, c2, c3 = st.columns([3, 1, 1])
        c4 = None
    else:
        c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    party_str = f" ({party})" if party else ""
    c1.markdown(f"**{name}**{party_str}")
    if subtitle:
        c1.caption(subtitle)
    if url:
        c1.markdown(f"[Official profile]({url})")
    if c2.button("Research", key=f"res_{key_prefix}"):
        try:
            cq = CandidateQuery(
                name=effective_rq.get("name", name),
                state=effective_rq.get("state") if effective_rq.get("state") and len(str(effective_rq.get("state"))) == 2 else None,
                cycle=effective_rq.get("cycle"),
                office=(effective_rq.get("office") or "")[:100] if effective_rq.get("office") and len(str(effective_rq.get("office"))) >= 2 else None,
            )
            with st.spinner(f"Researching {name}..."):
                res = run_async(
                    service.research_candidate(cq),
                    tag="ballot" if from_ballot else "speech_broad",
                )
            res_key = "ballot_research_result" if from_ballot else "speech_research_result"
            st.session_state[res_key] = res
            if not from_ballot:
                st.session_state["speech_tab_error"] = None
                st.session_state["speech_tab_notice"] = f"Loaded Candidate Brief for {name} below."
                st.rerun()
        except Exception as exc:
            err_msg = f"Research failed for {name}: {_format_ui_error(exc)}"
            if from_ballot:
                st.error(err_msg)
            else:
                st.session_state["speech_tab_error"] = err_msg
                st.rerun()
    if c3.button("+ Compare", key=f"cmp_{key_prefix}"):
        pool = st.session_state["compare_pool"]
        if len(pool) >= 4:
            msg = "Comparison pool holds up to 4 politicians."
            if from_ballot:
                st.warning(msg)
            else:
                st.session_state["speech_tab_notice"] = msg
                st.rerun()
        elif not any(p["name"].casefold() == effective_rq["name"].casefold() for p in pool):
            idx = len(pool)
            pool.append(effective_rq)
            st.session_state[f"cmp_name_{idx}"] = effective_rq.get("name", "")
            st.session_state[f"cmp_state_{idx}"] = effective_rq.get("state", "")
            st.session_state[f"cmp_office_{idx}"] = effective_rq.get("office", "")
            st.session_state[f"cmp_cycle_{idx}"] = str(effective_rq["cycle"]) if effective_rq.get("cycle") else ""
            msg = f"Added {effective_rq['name']} to the Compare Politicians tab."
            if from_ballot:
                st.success(msg)
            else:
                st.session_state["speech_tab_notice"] = msg
                st.rerun()
        else:
            msg = f"{effective_rq['name']} is already in the Compare Politicians tab."
            if from_ballot:
                st.info(msg)
            else:
                st.session_state["speech_tab_notice"] = msg
                st.rerun()
    if not from_ballot and c4 is not None and c4.button("🎙️ Speeches", key=f"sp_{key_prefix}"):
        try:
            with st.spinner(f"Finding and summarizing speeches & essays for {effective_rq['name']}..."):
                _load_speeches_for_candidate(
                    effective_rq["name"],
                    state=effective_rq.get("state"),
                    office=effective_rq.get("office"),
                )
            st.rerun()
        except Exception as exc:
            st.session_state["speech_tab_error"] = (
                f"Could not load speeches for {effective_rq['name']}: {_format_ui_error(exc)}"
            )
            st.rerun()


# --- Tab 1: My Ballot & Representatives ---
with tab_ballot:
    bal_hdr, bal_cancel = st.columns([4, 1])
    bal_hdr.subheader("Find Ballot Contests & Current Representatives")
    if bal_cancel.button("⏹️ Cancel Lookup", key="cancel_ballot_btn"):
        cancel_tasks("ballot")
        st.info("Cancelled ballot/candidate lookup.")
    st.caption(
        "Combines Google Civic active ballots (when an election is live) with year-round "
        "federal/state district lookup (Census Geocoder + Congress.gov + Open States + FEC)."
    )

    lookup_mode = st.radio(
        "Lookup Method",
        ["Filter by City & State", "By Street Address"],
        horizontal=True,
    )

    elections_info = run_async(service.list_elections())
    active_elections = elections_info.get("elections") or []
    election_choices: dict[str, str | None] = {"Auto-detect active election": None}
    for el in active_elections:
        label = f"{el.get('name', 'Election')} ({el.get('electionDay', '')}) [ID {el.get('id')}]"
        election_choices[label] = str(el.get("id"))

    selected_address: str | None = None
    selected_city: str | None = None
    selected_state: str | None = None

    if lookup_mode == "Filter by City & State":
        state_codes = sorted(STATE_FIPS.keys())
        c_st, c_filter = st.columns([1, 2])
        selected_state = c_st.selectbox(
            "State",
            options=state_codes,
            format_func=lambda code: f"{code} — {STATE_FIPS[code][1]}",
        )
        all_cities = run_async(service.list_state_cities(selected_state))
        city_query = c_filter.text_input(
            "Type letters your city contains to narrow options",
            placeholder="e.g. aust, spring, oak...",
        )
        needle = city_query.strip().casefold()
        filtered_cities = (
            [c for c in all_cities if needle in c.casefold()] if needle else all_cities
        )

        if filtered_cities:
            if len(filtered_cities) == 1:
                st.success(f"Narrowed to 1 city: **{filtered_cities[0]}, {selected_state}**")
            else:
                st.caption(f"{len(filtered_cities)} matching cities in {selected_state}")
            selected_city = st.selectbox("Matching Cities", options=filtered_cities)
        else:
            if all_cities and needle:
                st.warning("No Census-listed city matched those letters; using your typed text instead.")
            selected_city = city_query.strip() or None
    else:
        selected_address = st.text_input(
            "Residential Street Address",
            placeholder="1600 Pennsylvania Ave NW, Washington, DC 20500",
        )

    el_col1, el_col2 = st.columns([3, 1])
    chosen_el_label = el_col1.selectbox("Google Civic Election (optional)", options=list(election_choices.keys()))
    manual_eid = el_col2.text_input("Or Election ID", placeholder="e.g. 9000")
    effective_eid = manual_eid.strip() or election_choices[chosen_el_label]

    if st.button("Look Up Ballot & Representatives", type="primary"):
        try:
            q = BallotQuery(
                address=selected_address.strip() if selected_address else None,
                city=selected_city.strip() if selected_city else None,
                state=selected_state,
                election_id=effective_eid,
            )
            with st.spinner("Looking up ballot contests and district representatives..."):
                st.session_state["ballot_result"] = run_async(service.ballot_lookup(q), tag="ballot")
                st.session_state["ballot_research_result"] = None
        except ValidationError as exc:
            st.warning(exc.errors()[0]["msg"])
        except ServiceError as exc:
            st.error(exc.detail)

    ballot_data = st.session_state.get("ballot_result")
    if ballot_data:
        loc = ballot_data.get("location_info") or {}
        loc_parts = [
            p
            for p in (
                loc.get("city"),
                loc.get("county") and f"{loc['county']} County",
                ballot_data.get("state"),
                loc.get("congressional_district")
                and f"Congressional District {loc['congressional_district']}",
            )
            if p
        ]
        if loc_parts:
            st.caption(f"Resolved location ({loc.get('geocoder', 'lookup')}): " + " · ".join(loc_parts))

        election = ballot_data.get("election") or {}
        if election:
            st.markdown(f"### {election.get('name', 'Election')} ({election.get('electionDay', '')})")
        st.info(
            f"{ballot_data.get('notice', '')} Official election office: {ballot_data.get('official_url')}"
        )

        if ballot_data.get("civic_error"):
            with st.expander("Google Civic API Diagnostic", expanded=False):
                st.code(f"status={ballot_data.get('civic_status')} | {ballot_data['civic_error']}")
                st.caption(
                    "Google Civic `voterinfo` only returns contests shortly before an election "
                    "and retired its year-round representatives endpoint in April 2025."
                )

        contests = ballot_data.get("candidate_contests") or []
        if contests:
            st.markdown("### Active Ballot Contests")
            for ci, contest in enumerate(contests):
                district = f" — {contest['district']}" if contest.get("district") else ""
                with st.expander(f"{contest.get('office', 'Contest')}{district}", expanded=True):
                    for ki, cand in enumerate(contest.get("candidates", [])):
                        _render_person_action_row(
                            cand["name"],
                            cand.get("party"),
                            None,
                            cand.get("candidate_url"),
                            cand.get("research_query"),
                            f"ballot_{ci}_{ki}",
                        )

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

        reps = ballot_data.get("current_representatives") or []
        if reps:
            st.markdown("### Current Federal & State Representatives")
            for ri, rep in enumerate(reps):
                _render_person_action_row(
                    rep["name"],
                    rep.get("party"),
                    f"{rep.get('office', '')} · Source: {rep.get('source', '')}",
                    rep.get("url"),
                    rep.get("research_query"),
                    f"rep_{ri}",
                )

        fec_cands = ballot_data.get("federal_candidates") or []
        if fec_cands:
            with st.expander(f"Active Federal Candidate Filings ({len(fec_cands)})", expanded=not contests):
                for fi, fc in enumerate(fec_cands):
                    years = ", ".join(str(y) for y in fc.get("election_years", []))
                    sub = f"{fc.get('office', '')} · Cycles: {years}" if years else fc.get("office", "")
                    _render_person_action_row(
                        fc["name"],
                        fc.get("party"),
                        sub,
                        fc.get("url"),
                        fc.get("research_query"),
                        f"fec_{fi}",
                    )

    if st.session_state.get("ballot_research_result"):
        st.divider()
        br = st.session_state["ballot_research_result"]
        st.markdown(f"### Candidate Brief: {br['candidate']['name']}")
        _render_candidate_report(br, active_lang)

# --- Tab 2: Broad Speech Summary ---
with tab_speech:
    sp_hdr, sp_cancel = st.columns([4, 1])
    sp_hdr.subheader("Broad Speech & Essay Summary")
    if sp_cancel.button("⏹️ Cancel Retrieval", key="cancel_broad_speech_btn"):
        cancel_tasks("speech_broad")
        st.session_state["speech_tab_error"] = None
        st.session_state["speech_tab_notice"] = "Stopped retrieving speeches & essays."
        st.rerun()
    st.caption(
        "Discover a politician's public speeches and essays and generate a comprehensive overview of their views, "
        "main claims, and current-event positions. To inspect a single speech or paste text/URL, use **📄 Specific Speech**."
    )

    if st.session_state.get("speech_tab_error"):
        st.error(st.session_state["speech_tab_error"])
    if st.session_state.get("speech_tab_notice"):
        st.info(st.session_state["speech_tab_notice"])

    st.markdown("#### Filter Candidates by State")
    st_col1, st_col2 = st.columns([2, 1])
    sp_state_codes = sorted(STATE_FIPS.keys())
    chosen_sp_state = st_col1.selectbox(
        "State",
        options=sp_state_codes,
        format_func=lambda code: f"{code} — {STATE_FIPS[code][1]}",
        key="speech_filter_state",
    )
    st_col2.markdown("<br>", unsafe_allow_html=True)
    if st_col2.button("List Candidates in State", type="primary", key="list_state_cands_btn"):
        try:
            st.session_state["speech_tab_error"] = None
            st.session_state["speech_tab_notice"] = None
            with st.spinner(f"Loading candidates in {STATE_FIPS[chosen_sp_state][1]}..."):
                raw_state_cands = run_async(
                    service.list_state_candidates(chosen_sp_state), tag="speech_broad"
                )
            if raw_state_cands.get("candidates") and hasattr(service, "filter_candidates_with_speeches"):
                with st.spinner("Checking which candidates have speech data across APIs..."):
                    avail = run_async(
                        service.filter_candidates_with_speeches(raw_state_cands["candidates"]),
                        tag="speech_broad",
                    )
                raw_state_cands["speech_availability"] = avail
            st.session_state["speech_state_candidates"] = raw_state_cands
            st.session_state["speech_research_result"] = None
            if not raw_state_cands.get("candidates"):
                st.session_state["speech_tab_error"] = (
                    f"No candidates returned for {STATE_FIPS[chosen_sp_state][1]}. "
                    "Configure at least one candidate/AI key (`FEC_API_KEY`, `CONGRESS_API_KEY`, "
                    "`OPENSTATES_API_KEY`, or `GOOGLE_API_KEY`)."
                )
        except concurrent.futures.CancelledError:
            st.session_state["speech_tab_notice"] = "Cancelled candidate & speech availability retrieval."
        except Exception as exc:
            st.session_state["speech_tab_error"] = (
                f"Failed to load candidates for {STATE_FIPS[chosen_sp_state][1]}: {_format_ui_error(exc)}"
            )
        st.rerun()

    only_with_speeches = st.checkbox(
        "Only display candidates with available speech data",
        value=True,
        key="speech_only_with_data",
        help="Checks GovInfo, Congress.gov, Internet Archive, Federal Register, Wikisource, and Google Search and hides candidates with no matching speeches.",
    )

    preset_cand = st.session_state.get("speech_candidate") or {}
    with st.form("politician_speech_search_form"):
        st.caption("Search any politician directly by name (or click 🎙️ Speeches in the state list below):")
        sc1, sc2, sc3 = st.columns([2, 1, 2])
        p_name = sc1.text_input(
            "Politician / Candidate Name",
            value=preset_cand.get("name", ""),
            placeholder="Pick from state list below or type a name (e.g. Nancy Pelosi)...",
        )
        p_state = sc2.text_input(
            "State (optional, 2 letters)",
            value=preset_cand.get("state") or "",
            max_chars=2,
            placeholder="CA",
        )
        p_topic = sc3.text_input(
            "Topic Filter (optional)",
            value=preset_cand.get("topic") or "",
            placeholder="e.g. economy, healthcare",
        )
        find_submitted = st.form_submit_button("Summarize Speeches (Broad)", type="primary")

    if find_submitted:
        if not p_name.strip():
            st.session_state["speech_tab_error"] = "Please enter a politician or candidate name before submitting."
            st.rerun()
        try:
            with st.spinner(f"Finding and summarizing speeches & essays for {p_name.strip()}..."):
                _load_speeches_for_candidate(
                    p_name.strip(),
                    state=p_state.strip().upper() or None,
                    office=preset_cand.get("office"),
                    topic=p_topic.strip() or None,
                )
            st.rerun()
        except Exception as exc:
            st.session_state["speech_tab_error"] = (
                f"Could not discover speeches for {p_name.strip()}: {_format_ui_error(exc)}"
            )
            st.rerun()

    if st.session_state.get("discovered_speeches") or st.session_state.get("speech_research_result"):
        _render_broad_speech_panel("broad", active_lang)
        if st.session_state.get("speech_research_result"):
            st.divider()
            sr = st.session_state["speech_research_result"]
            st.markdown(f"### Candidate Brief: {sr['candidate']['name']}")
            _render_candidate_report(sr, active_lang)
        st.divider()

    state_cands_data = st.session_state.get("speech_state_candidates")
    if state_cands_data:
        all_state_cands = state_cands_data.get("candidates") or []
        st_label = state_cands_data.get("state_name") or state_cands_data.get("state", "")
        sources_str = ", ".join(state_cands_data.get("sources_used") or []) or "none"

        avail = state_cands_data.get("speech_availability")
        if only_with_speeches and all_state_cands and avail is None:
            if hasattr(service, "filter_candidates_with_speeches"):
                try:
                    with st.spinner("Checking which candidates have speech data across APIs..."):
                        avail = run_async(service.filter_candidates_with_speeches(all_state_cands))
                    state_cands_data["speech_availability"] = avail
                except Exception as exc:
                    st.error(f"Speech availability check failed: {_format_ui_error(exc)}")
            else:
                st.warning(
                    "`service.py` on this deployment is out of date (`filter_candidates_with_speeches` not found). "
                    "Make sure all updated files are pushed to GitHub and reboot the app."
                )

        if only_with_speeches and avail is not None:
            candidate_pool = avail.get("candidates") or []
            active_apis = ", ".join(avail.get("active_speech_apis") or [])
            st.caption(
                f"{len(candidate_pool)} of {len(all_state_cands)} candidates in {st_label} have speech data "
                f"({avail.get('hidden_count', 0)} hidden · Checked {avail.get('checked_count', 0)} via: {active_apis}; "
                f"Candidate sources: {sources_str})"
            )
            if avail.get("insufficient_data"):
                missing_govinfo = (
                    " Configure `GOVINFO_API_KEY` for full Congressional Record (`CREC`) floor-speech search."
                    if not status.get("govinfo_configured")
                    else ""
                )
                st.warning(
                    f"Insufficient speech data for most candidates in {st_label}: only "
                    f"{len(candidate_pool)} of {avail.get('checked_count', 0)} checked candidates had speeches in "
                    f"current APIs ({active_apis}).{missing_govinfo} "
                    "State legislators and local/challenger candidates often lack coverage in federal archives—"
                    "uncheck the filter above to try AI web search per candidate."
                )
        else:
            candidate_pool = all_state_cands
            st.caption(f"{len(all_state_cands)} candidates/officials found in {st_label} (Sources: {sources_str})")

        if candidate_pool:
            filter_text = st.text_input(
                "Filter candidate list by name, party, or office",
                placeholder="e.g. Senator, Democrat, Smith...",
                key="speech_cand_list_filter",
            )
            needle = filter_text.strip().casefold()
            visible_cands = [
                c
                for c in candidate_pool
                if not needle
                or needle in (c.get("name") or "").casefold()
                or needle in (c.get("party") or "").casefold()
                or needle in (c.get("office") or "").casefold()
            ]
            st.caption(f"Showing {len(visible_cands)} of {len(candidate_pool)} in {st_label}")
            has_active_output = bool(
                st.session_state.get("discovered_speeches") or st.session_state.get("speech_research_result")
            )
            with st.expander(f"Candidates in {st_label} ({len(visible_cands)})", expanded=not has_active_output):
                for ci, cand in enumerate(visible_cands):
                    speech_badge = ""
                    if cand.get("speech_count"):
                        sp_srcs = ", ".join(cand.get("speech_sources") or [])
                        speech_badge = f" · 🎙️ {cand['speech_count']} speech matches ({sp_srcs})"
                    elif cand.get("speech_sources"):
                        sp_srcs = ", ".join(cand.get("speech_sources") or [])
                        speech_badge = f" · 🎙️ Transcripts via {sp_srcs}"
                    sub = f"{cand.get('office', '')} · Source: {cand.get('source', '')}{speech_badge}".strip(" ·")
                    _render_person_action_row(
                        cand["name"],
                        cand.get("party"),
                        sub,
                        cand.get("url"),
                        cand.get("research_query"),
                        f"sp_state_{state_cands_data.get('state', '')}_{ci}",
                        from_ballot=False,
                    )
        elif not all_state_cands:
            st.info(
                f"No candidates returned for {st_label}. Configure `FEC_API_KEY`, "
                "`CONGRESS_API_KEY`, `OPENSTATES_API_KEY`, or `GOOGLE_API_KEY`."
            )
        else:
            st.info(
                f"No candidates in {st_label} had speeches in the current speech APIs. "
                "Uncheck **Only display candidates with available speech data** above to view all candidates or use the name search above."
            )

# --- Tab 3: Specific Speech Selection & Summarizer (Dedicated Space) ---
with tab_specific_speech:
    spec_hdr, spec_cancel = st.columns([4, 1])
    spec_hdr.subheader("Specific Speech / Essay Selection & Summarizer")
    if spec_cancel.button("⏹️ Cancel Retrieval", key="cancel_specific_speech_btn"):
        cancel_tasks("speech_specific")
        st.session_state["specific_speech_error"] = None
        st.session_state["direct_speech_error"] = None
        st.info("Stopped speech/essay retrieval & summarization.")
    st.caption(
        "Dedicated workspace for choosing an individual speech or essay (most recent to oldest), "
        "pasting a transcript, or summarizing a specific public speech URL."
    )

    spec_mode = st.radio(
        "Input Source",
        ["Select Specific Speech by Politician", "Paste Transcript", "Public Speech URL"],
        horizontal=True,
        key="specific_speech_mode",
    )

    if spec_mode == "Select Specific Speech by Politician":
        spec_cand = st.session_state.get("speech_candidate") or {}
        spec_disc = st.session_state.get("discovered_speeches")

        with st.form("specific_speech_lookup_form"):
            st.caption("Load a politician's speeches & essays (or pick directly from the ones already loaded in Broad Speech Summary):")
            ssc1, ssc2, ssc3 = st.columns([2, 1, 2])
            s_name = ssc1.text_input(
                "Politician Name",
                value=spec_cand.get("name", ""),
                placeholder="e.g. Nancy Pelosi, Bernie Sanders",
            )
            s_state = ssc2.text_input(
                "State (optional, 2 letters)",
                value=spec_cand.get("state") or "",
                max_chars=2,
                placeholder="CA",
            )
            s_topic = ssc3.text_input(
                "Topic Filter (optional)",
                value=spec_cand.get("topic") or "",
                placeholder="e.g. economy, healthcare",
            )
            load_spec_list = st.form_submit_button("Load Speech List", type="primary")

        if load_spec_list:
            if not s_name.strip():
                st.session_state["specific_speech_error"] = "Please enter a politician name to load speeches."
            else:
                try:
                    st.session_state["specific_speech_error"] = None
                    req = SpeechSearchRequest(
                        speaker=s_name.strip(),
                        state=s_state.strip().upper() or None,
                        office=spec_cand.get("office"),
                        topic=s_topic.strip() or None,
                        limit=10,
                    )
                    with st.spinner(f"Loading speech list for {s_name.strip()}..."):
                        discovered = run_async(service.find_speeches(req), tag="speech_specific")
                    st.session_state["speech_candidate"] = {
                        "name": s_name.strip(),
                        "state": s_state.strip().upper() or None,
                        "office": spec_cand.get("office"),
                        "topic": s_topic.strip() or None,
                    }
                    st.session_state["discovered_speeches"] = discovered
                    st.session_state["specific_speech_output"] = None
                    st.rerun()
                except Exception as exc:
                    st.session_state["specific_speech_error"] = (
                        f"Could not load speeches for {s_name.strip()}: {_format_ui_error(exc)}"
                    )

        if st.session_state.get("specific_speech_error"):
            st.error(st.session_state["specific_speech_error"])

        spec_cand = st.session_state.get("speech_candidate") or {}
        spec_disc = st.session_state.get("discovered_speeches")
        if spec_cand and spec_disc:
            speeches = spec_disc.get("speeches") or []
            speaker = spec_cand["name"]
            st.markdown(f"#### Select a Specific Speech or Essay by {speaker}")
            if not speeches:
                st.info(
                    f"No speeches or essays were found for {speaker}. Try another spelling or use **Paste Transcript** / **Public Speech URL**."
                )
            else:
                grouped = group_speeches_within_24h(speeches)
                grp_idx = st.selectbox(
                    "Choose a speech category (speeches within 24 hours are grouped together)",
                    options=list(range(len(grouped))),
                    format_func=lambda i: grouped[i]["label"],
                    key="specific_group_idx",
                )
                chosen_group = grouped[grp_idx]
                group_speeches = chosen_group["speeches"]

                if len(group_speeches) > 1:
                    st.caption(
                        f"This 24-hour category contains {len(group_speeches)} speeches ({chosen_group['date_range']}). "
                        "Select one below or summarize all speeches in this 24-hour window together."
                    )
                    sub_labels = ["All speeches in this 24-hour category"] + [
                        f"{i + 1}. {sp.get('date', 'Unknown')} · {sp.get('title', 'Speech')}"
                        + (f" — {sp['venue_or_event']}" if sp.get("venue_or_event") else "")
                        for i, sp in enumerate(group_speeches)
                    ]
                    sub_choice = st.selectbox(
                        "Pick a speech inside this 24-hour category",
                        options=list(range(len(sub_labels))),
                        format_func=lambda i: sub_labels[i],
                        key="specific_pick_idx",
                    )
                    summarize_whole_group = sub_choice == 0
                    chosen = None if summarize_whole_group else group_speeches[sub_choice - 1]
                else:
                    summarize_whole_group = False
                    chosen = group_speeches[0]

                if summarize_whole_group:
                    for sp in group_speeches:
                        u = sp.get("url") or ""
                        t = sp.get("title", "Speech")
                        st.markdown(f"- **{sp.get('date', 'Unknown')}** · " + (f"[{t}]({u})" if u else t))
                elif chosen is not None:
                    if chosen.get("summary_snippet"):
                        st.caption(chosen["summary_snippet"])
                    if chosen.get("url"):
                        st.markdown(f"[Open speech/essay source]({chosen['url']})")

                verify_one = st.checkbox(
                    "Verify factual claims with Google Search",
                    value=False,
                    key="specific_verify_claims",
                )
                btn_label = (
                    f"Summarize 24-Hour Category ({len(group_speeches)} speeches)"
                    if summarize_whole_group
                    else "Summarize Selected Speech / Essay"
                )
                if st.button(btn_label, type="primary", key="specific_summarize_btn"):
                    try:
                        st.session_state["specific_speech_error"] = None
                        if summarize_whole_group:
                            breq = BroadSpeechSummaryRequest(
                                speaker=speaker,
                                state=spec_cand.get("state") if spec_cand.get("state") and len(spec_cand["state"]) == 2 else None,
                                office=spec_cand.get("office") or None,
                                topic=spec_cand.get("topic") or None,
                                verify_claims=verify_one,
                            )
                            items = [SpeechCandidateItem(**s) for s in group_speeches]
                            with st.spinner(f"Summarizing {len(items)} speeches in '{chosen_group['label']}'..."):
                                res = run_async(
                                    service.broad_speech_summary(breq, speeches=items),
                                    tag="speech_specific",
                                )
                            st.session_state["specific_speech_output"] = res["summary"]
                        else:
                            assert chosen is not None
                            req = SpeechSummarizeRequest(
                                speech_url=(chosen.get("url") or "").strip() or None,
                                speaker=speaker,
                                title=chosen.get("title"),
                                date=chosen.get("date"),
                                verify_claims=verify_one,
                                allow_search_fallback=True,
                            )
                            with st.spinner(f"Summarizing '{chosen.get('title', 'speech')}'..."):
                                res = run_async(service.summarize_speech(req), tag="speech_specific")
                            st.session_state["specific_speech_output"] = res["summary"]
                    except Exception as exc:
                        st.session_state["specific_speech_output"] = None
                        st.session_state["specific_speech_error"] = (
                            f"Could not summarize selected item: {_format_ui_error(exc)}"
                        )

                if st.session_state.get("specific_speech_error"):
                    st.error(st.session_state["specific_speech_error"])
                if st.session_state.get("specific_speech_output"):
                    st.divider()
                    _render_speech_summary_output(
                        st.session_state["specific_speech_output"], active_lang, is_broad=False
                    )
        else:
            st.info(
                "Enter a politician name above (or select a politician in **🎙️ Broad Speech Summary**) to populate their list of speeches."
            )
    else:
        with st.form("speech_form"):
            if spec_mode == "Paste Transcript":
                speech_text = st.text_area("Speech Transcript", height=220, placeholder="Paste full or partial speech transcript (at least 50 characters)...")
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
            st.session_state["direct_speech_error"] = None
            if spec_mode == "Paste Transcript" and (not speech_text or len(speech_text.strip()) < 50):
                st.session_state["direct_speech_error"] = (
                    "Please paste a speech transcript of at least 50 characters before clicking Summarize Speech."
                )
            elif spec_mode == "Public Speech URL" and (not speech_url or not speech_url.strip()):
                st.session_state["direct_speech_error"] = (
                    "Please enter a valid public speech URL (starting with http:// or https://)."
                )
            else:
                try:
                    req = SpeechSummarizeRequest(
                        text=speech_text.strip() if speech_text else None,
                        speech_url=speech_url.strip() if speech_url else None,
                        speaker=speaker.strip() or None,
                        title=speech_title.strip() or None,
                        date=speech_date.strip() or None,
                        verify_claims=verify_claims,
                        allow_search_fallback=bool(speech_url and service.engine is not None),
                    )
                    with st.spinner("Analyzing speech..."):
                        res = run_async(service.summarize_speech(req), tag="speech_specific")
                    st.session_state["direct_speech_output"] = res["summary"]
                except Exception as exc:
                    st.session_state["direct_speech_output"] = None
                    st.session_state["direct_speech_error"] = (
                        f"Could not summarize speech: {_format_ui_error(exc)}"
                    )

        if st.session_state.get("direct_speech_error"):
            st.error(st.session_state["direct_speech_error"])
        if st.session_state.get("direct_speech_output"):
            _render_speech_summary_output(
                st.session_state["direct_speech_output"], active_lang, is_broad=False
            )

# --- Tab 4: Current Event Views ---
with tab_views:
    vw_hdr, vw_cancel = st.columns([4, 1])
    vw_hdr.subheader("Politician Views on Current Events")
    if vw_cancel.button("⏹️ Cancel Search", key="cancel_views_btn"):
        cancel_tasks("views")
        st.info("Cancelled current-event views lookup.")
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
                res = run_async(service.current_event_views(q), tag="views")
            views = _translate_payload(res["views"], active_lang)
            st.caption(res.get("notice", ""))
            st.markdown(f"### {views['politician']} on {views['topic']}")
            st.write(views.get("summary", ""))
            _render_attributed_items("Dated Positions & Quotes", views.get("dated_positions", []))
            if views.get("stance_shifts_or_nuance"):
                st.markdown("**Stance Shifts & Nuance**")
                for s in views["stance_shifts_or_nuance"]:
                    st.markdown(f"- {s}")
            _render_attributed_items("Related Legislative / Official Actions", views.get("related_actions", []))
            if views.get("missing_evidence"):
                st.markdown("**Missing Evidence**")
                for m in views["missing_evidence"]:
                    st.markdown(f"- {m}")
            _render_sources(views.get("sources", []))
            _render_official_records(res.get("records", []))
        except concurrent.futures.CancelledError:
            st.info("Current-event views lookup cancelled.")
        except (ValidationError, ValueError) as exc:
            st.warning(str(exc))
        except ServiceError as exc:
            st.error(exc.detail)

# --- Tab 5: Compare Politicians ---
with tab_compare:
    cmp_hdr, cmp_cancel = st.columns([4, 1])
    cmp_hdr.subheader("Compare Politicians Side-by-Side")
    if cmp_cancel.button("⏹️ Cancel Comparison", key="cancel_compare_btn"):
        cancel_tasks("compare")
        st.info("Cancelled politician comparison.")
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
                res = run_async(service.compare_politicians(req), tag="compare")

            comp = _translate_payload(res.get("comparison"), active_lang)
            if comp:
                st.markdown("### Side-by-Side Comparison")
                st.write(comp.get("overview", ""))
                if comp.get("shared_positions"):
                    st.markdown("**Shared Positions**")
                    for sp in comp["shared_positions"]:
                        st.markdown(f"- {sp}")

                for row in comp.get("issue_comparisons", []):
                    with st.expander(f"Issue: {row['issue']}", expanded=True):
                        p_cols = st.columns(len(row.get("positions", [])) or 1)
                        for pcol, pos in zip(p_cols, row.get("positions", [])):
                            with pcol:
                                st.markdown(f"**{pos['politician']}**")
                                st.write(pos["position"])
                                for u in pos.get("source_urls", []):
                                    st.markdown(f"[source]({u})")
                        st.markdown(f"**Key differences:** {row.get('key_differences', '')}")
                        if row.get("evidence_gaps"):
                            st.caption(f"Evidence gaps: {row['evidence_gaps']}")

                if comp.get("record_contrasts"):
                    st.markdown("**Record Contrasts**")
                    for rc in comp["record_contrasts"]:
                        st.markdown(f"- {rc}")
                st.caption(comp.get("methodology_note", ""))

            st.markdown("### Individual Grounded Profiles")
            rcols = st.columns(len(res["candidates"]))
            for rcol, cand_res in zip(rcols, res["candidates"]):
                with rcol:
                    st.markdown(f"#### {cand_res['candidate']['name']}")
                    _render_candidate_report(cand_res, active_lang)
        except concurrent.futures.CancelledError:
            st.info("Politician comparison cancelled.")
        except (ValidationError, ValueError) as exc:
            st.warning(str(exc))
        except ServiceError as exc:
            st.error(exc.detail)


# --- Tab 5: Bills, Rules & Official Records (Adapted Assistant + Direct Tools) ---
with tab_records:
    st.subheader("Federal & State Bills, Regulations, GovInfo & FEC Finances")
    st.caption(
        "Ask questions in plain language using live official APIs (Congress.gov, Open States, "
        "Federal Register, GovInfo, FEC) with neutral-glossary translation, or run direct lookups."
    )

    records_mode = st.radio(
        "Mode",
        ["💬 Ask Civic Records Assistant", "🔎 Direct Official Lookups"],
        horizontal=True,
    )

    if records_mode == "💬 Ask Civic Records Assistant":
        hdr_col, clr_col = st.columns([4, 1])
        hdr_col.caption(
            "Examples: *Explain 119th Congress H.R. 1 in simple terms*, "
            "*Search California bills on data privacy*, "
            "*Find recent Federal Register rules on student loans*, "
            "*Show campaign finances for Warren*."
        )
        if clr_col.button("Clear Chat"):
            st.session_state["civic_chat_history"] = []
            st.rerun()

        for msg in st.session_state["civic_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tools_used"):
                    st.caption(f"Tools used: {', '.join(dict.fromkeys(msg['tools_used']))}")

        user_question = st.chat_input("Ask about a US federal/state bill, rule, GovInfo document, or FEC finances...")
        if user_question:
            st.session_state["civic_chat_history"].append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            history_turns = [
                ChatTurn(role=m["role"], content=m["content"])
                for m in st.session_state["civic_chat_history"][:-1][-10:]
            ]
            try:
                req = CivicAssistantRequest(
                    question=user_question,
                    history=history_turns,
                    target_language=active_lang if active_lang != "en" else None,
                )
                with st.chat_message("assistant"):
                    with st.spinner("Checking official records..."):
                        res = run_async(service.ask_civic_assistant(req))
                    st.markdown(res["answer"])
                    if res.get("tools_used"):
                        st.caption(f"Tools used: {', '.join(dict.fromkeys(res['tools_used']))}")
                st.session_state["civic_chat_history"].append(
                    {
                        "role": "assistant",
                        "content": res["answer"],
                        "tools_used": res.get("tools_used", []),
                    }
                )
            except (ValidationError, ValueError) as exc:
                st.warning(str(exc))
            except ServiceError as exc:
                st.error(exc.detail)
    else:
        lookup_type = st.selectbox(
            "Official Registry",
            [
                "Federal Bill (Congress.gov)",
                "State Bills & Legislators (Open States)",
                "Federal Regulations & Executive Orders (Federal Register)",
                "Recent Official Documents (GovInfo)",
                "Campaign Finance Totals (FEC)",
            ],
        )

        if lookup_type == "Federal Bill (Congress.gov)":
            with st.form("fed_bill_form"):
                fc1, fc2, fc3 = st.columns(3)
                congress_num = fc1.number_input("Congress", min_value=93, max_value=200, value=119)
                bill_type = fc2.selectbox("Bill Type", ["hr", "s", "hjres", "sjres", "hconres", "sconres", "hres", "sres"])
                bill_num = fc3.number_input("Bill Number", min_value=1, value=1)
                include_text = st.checkbox("Fetch bill text excerpt", value=True)
                submitted = st.form_submit_button("Look Up Federal Bill", type="primary")
            if submitted:
                res = run_async(
                    service.lookup_federal_bill(
                        FederalBillQuery(
                            congress=int(congress_num),
                            bill_type=bill_type,
                            number=int(bill_num),
                            include_text=include_text,
                        )
                    )
                )
                st.json(res)

        elif lookup_type == "State Bills & Legislators (Open States)":
            with st.form("state_bill_form"):
                sc1, sc2 = st.columns([1, 3])
                st_code = sc1.selectbox("State", sorted(STATE_FIPS.keys()))
                st_query = sc2.text_input("Bill Search Query (or leave blank for legislators)", placeholder="data privacy")
                leg_name = st.text_input("Optional Legislator Name Filter", placeholder="Leave blank for bill search")
                submitted = st.form_submit_button("Search State Records", type="primary")
            if submitted:
                try:
                    if leg_name.strip() or not st_query.strip():
                        res = run_async(service.lookup_state_legislators(st_code, leg_name.strip()))
                    else:
                        res = run_async(
                            service.search_state_legislation(
                                StateBillsQuery(state=st_code, query=st_query.strip(), limit=10)
                            )
                        )
                    st.json(res)
                except (ValidationError, ServiceError) as exc:
                    st.warning(getattr(exc, "detail", None) or exc.errors()[0]["msg"])

        elif lookup_type == "Federal Regulations & Executive Orders (Federal Register)":
            with st.form("fr_form"):
                fr1, fr2, fr3 = st.columns([3, 1, 1])
                fr_term = fr1.text_input("Search Term", placeholder="student loans")
                fr_type = fr2.selectbox("Type", ["", "RULE", "PRORULE", "NOTICE", "PRESDOCU"])
                fr_limit = fr3.number_input("Limit", min_value=1, max_value=20, value=5)
                submitted = st.form_submit_button("Search Federal Register", type="primary")
            if submitted and fr_term.strip():
                try:
                    res = run_async(
                        service.search_regulations(
                            FederalRegisterQuery(term=fr_term.strip(), document_type=fr_type, limit=int(fr_limit))
                        )
                    )
                    st.json(res)
                except (ValidationError, ServiceError) as exc:
                    st.warning(getattr(exc, "detail", None) or exc.errors()[0]["msg"])

        elif lookup_type == "Recent Official Documents (GovInfo)":
            with st.form("govinfo_form"):
                gi1, gi2, gi3 = st.columns(3)
                collection = gi1.selectbox("Collection", ["BILLS", "CREC", "FR", "PLAW", "CFR"])
                days = gi2.number_input("Days Back", min_value=1, max_value=365, value=7)
                limit = gi3.number_input("Limit", min_value=1, max_value=50, value=10)
                submitted = st.form_submit_button("List GovInfo Packages", type="primary")
            if submitted:
                res = run_async(
                    service.list_govinfo(
                        GovInfoQuery(collection=collection, days=int(days), limit=int(limit))
                    )
                )
                st.json(res)

        else:
            with st.form("fec_finances_form"):
                cand_name = st.text_input("Candidate Name", placeholder="Warren")
                submitted = st.form_submit_button("Look Up FEC Campaign Finances", type="primary")
            if submitted and cand_name.strip():
                res = run_async(service.lookup_fec_finances(cand_name.strip()))
                st.json(res)
