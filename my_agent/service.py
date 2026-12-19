from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import re
import tempfile
import threading
from collections import Counter
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx

if __package__:
    from .agents import CivicAgentEngine, create_genai_client, sort_speeches_newest_first
    from .cache import CacheStore
    from .config import get_secret, sync_streamlit_secrets
    from .congress_tools import get_bill_info, get_bill_text
    from .fec_tools import get_candidate_finances, search_candidates
    from .federal_register_tools import search_federal_register
    from .govinfo_tools import list_recent_govinfo_packages
    from .openstates_tools import find_state_legislators, search_state_bills
    from .retrieval import (
        classify_source_kind,
        clean_transcript_text,
        fetch_ballot,
        fetch_civic_elections,
        fetch_official_records,
        fetch_official_speeches,
        fetch_speech_text,
        fetch_state_candidates,
        fetch_state_cities,
    )
    from .schemas import (
        AttributedSource,
        BallotQuery,
        BroadSpeechSummary,
        BroadSpeechSummaryRequest,
        CandidateQuery,
        CivicAssistantRequest,
        ComparisonRequest,
        CandidateReport,
        ComparisonSynthesis,
        CurrentEventViewsQuery,
        CurrentEventViewsReport,
        FederalBillQuery,
        FederalRegisterQuery,
        EvidenceItem,
        GovInfoQuery,
        IssueViewSection,
        SpeechCandidateItem,
        SpeechClaim,
        SpeechListResult,
        SpeechSearchRequest,
        SourceLogEntry,
        SpeechSummary,
        SpeechSummarizeRequest,
        StateBillsQuery,
        TranslationRequest,
    )
    from .translater_tools import translate_text as free_translate_text
else:
    from agents import CivicAgentEngine, create_genai_client, sort_speeches_newest_first
    from cache import CacheStore
    from config import get_secret, sync_streamlit_secrets
    from congress_tools import get_bill_info, get_bill_text
    from fec_tools import get_candidate_finances, search_candidates
    from federal_register_tools import search_federal_register
    from govinfo_tools import list_recent_govinfo_packages
    from openstates_tools import find_state_legislators, search_state_bills
    from retrieval import (
        classify_source_kind,
        clean_transcript_text,
        fetch_ballot,
        fetch_civic_elections,
        fetch_official_records,
        fetch_official_speeches,
        fetch_speech_text,
        fetch_state_candidates,
        fetch_state_cities,
    )
    from schemas import (
        AttributedSource,
        BallotQuery,
        BroadSpeechSummary,
        BroadSpeechSummaryRequest,
        CandidateQuery,
        CivicAssistantRequest,
        ComparisonRequest,
        CandidateReport,
        ComparisonSynthesis,
        CurrentEventViewsQuery,
        CurrentEventViewsReport,
        FederalBillQuery,
        FederalRegisterQuery,
        EvidenceItem,
        GovInfoQuery,
        IssueViewSection,
        SpeechCandidateItem,
        SpeechClaim,
        SpeechListResult,
        SpeechSearchRequest,
        SourceLogEntry,
        SpeechSummary,
        SpeechSummarizeRequest,
        StateBillsQuery,
        TranslationRequest,
    )
    from translater_tools import translate_text as free_translate_text

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent
TRANSLATE_TTL = 24 * 3600


def _describe_exception(exc: Exception) -> str:
    """Return a concise, secret-safe reason string for upstream failures."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "request timed out"
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 429 or "429" in str(exc) or "resource_exhausted" in str(exc).casefold():
        return (
            "Gemini API quota or rate limit exceeded (HTTP 429) â€” wait ~30â€“60s or check "
            "your Google AI Studio quota/billing"
        )
    if code in (401, 403):
        return f"Gemini API authentication/permission failed (HTTP {code})"
    if code == 404:
        return (
            "configured Gemini model was not found (HTTP 404) â€” check GEMINI_MODEL "
            "(recommended: gemini-3.8-flash)"
        )
    if code == 400:
        return "Gemini API rejected the request (HTTP 400)"
    if isinstance(code, int) and code >= 500:
        return f"Gemini service temporarily unavailable (HTTP {code})"
    msg = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {msg[:160]}" if msg else type(exc).__name__


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z]{3,}")
_BOILERPLATE_RE = re.compile(
    r"(cookie|privacy policy|skip to|javascript|subscribe|sign up|all rights reserved|menu|navigation|copyright|topic frequency|sponsor:|volunteer about blog|donate contact)",
    re.IGNORECASE,
)
_VIEWPOINT_KEYWORDS = {
    "economy", "jobs", "inflation", "tax", "taxes", "healthcare", "medicare", "medicaid",
    "climate", "energy", "education", "housing", "immigration", "border", "security",
    "rights", "voting", "democracy", "budget", "workers", "families", "act", "bill",
    "support", "oppose", "protect", "invest", "must", "should", "need", "believe",
    "argue", "propose", "ensure", "congress", "senate", "house", "legislation",
}
_STOPWORDS = {
    "the", "and", "that", "this", "with", "for", "are", "was", "were", "have", "has",
    "had", "not", "but", "from", "they", "their", "you", "your", "our", "all", "can",
    "will", "would", "there", "what", "when", "who", "which", "about", "more", "than",
    "into", "also", "been", "being", "them", "these", "those", "very", "just", "over",
}


def _extract_viewpoint_sentences(text: str, max_sentences: int = 6) -> list[str]:
    """Score and return high-signal policy/viewpoint sentences in original order."""
    clean = " ".join(clean_transcript_text(text).split())
    if not clean:
        return []
    raw_sentences = _SENTENCE_SPLIT_RE.split(clean)
    candidates: list[tuple[int, str]] = []
    words_all = [w for w in _WORD_RE.findall(clean.casefold()) if w not in _STOPWORDS]
    freq = Counter(words_all)

    for idx, sent in enumerate(raw_sentences[:180]):
        s = sent.strip()
        if len(s) < 45 or len(s) > 420:
            continue
        if _BOILERPLATE_RE.search(s) or "http://" in s or "https://" in s:
            continue
        candidates.append((idx, s))

    if not candidates:
        return []

    scored: list[tuple[float, int, str]] = []
    for idx, s in candidates:
        tokens = [w for w in _WORD_RE.findall(s.casefold()) if w not in _STOPWORDS]
        if not tokens:
            continue
        tf_score = sum(freq[w] for w in set(tokens)) / (len(tokens) ** 0.5)
        vp_hits = sum(1 for w in set(tokens) if w in _VIEWPOINT_KEYWORDS)
        has_num = 1.5 if any(ch.isdigit() for ch in s) else 0.0
        score = tf_score + (vp_hits * 3.0) + has_num
        scored.append((score, idx, s))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences]
    top.sort(key=lambda x: x[1])
    return [s for _, _, s in top]


def _compose_views_paragraph(speaker: str | None, sentences: list[str], fallback_titles: list[str]) -> str:
    """Compose a natural prose paragraph summarizing the speaker's views."""
    who = speaker or "The speaker"
    if sentences:
        body = " ".join(sentences[:5])
        return f"Across the retrieved remarks and writings, {who} outlines the following positions and arguments: {body}"
    # Do not fall back to titles/headlines as "summary" content.
    return (
        f"Full transcript text was not available in the retrieved records for {who}, so a reliable issue-by-issue "
        "summary could not be extracted from source passages. Open the linked sources directly for the speaker's own wording."
    )


_ISSUE_BUCKETS: dict[str, tuple[str, ...]] = {
    "Economy, inflation, and affordability": (
        "economy", "economic", "jobs", "inflation", "affordability", "cost", "costs", "prices",
        "workers", "wages", "small business", "growth", "housing", "groceries", "tariff", "tariffs",
        "regulation", "regulations", "opportunity", "american dream",
    ),
    "Government spending and national debt": (
        "spending", "debt", "deficit", "budget", "fiscal", "tax", "taxes", "trillion", "billion",
        "borrowing", "waste", "balanced budget", "appropriation", "appropriations",
    ),
    "Immigration, elections, and election security": (
        "immigration", "border", "asylum", "migrants", "election", "elections", "voting", "voter",
        "ballot", "save america", "interference", "citizenship",
    ),
    "Foreign policy and national security": (
        "china", "ccp", "russia", "ukraine", "iran", "israel", "nato", "defense", "military",
        "national security", "foreign", "allies", "sanctions", "taiwan", "veterans",
    ),
    "Healthcare and government programs": (
        "healthcare", "health care", "medicare", "medicaid", "prescription", "drug", "hospitals",
        "insurance", "social security", "fraud", "caregivers", "patients",
    ),
    "Government accountability and congressional reform": (
        "accountability", "reform", "lobbying", "stock trading", "ethics", "transparency",
        "oversight", "bureaucracy", "congress", "senate", "house", "constitution",
    ),
    "Energy, climate, and infrastructure": (
        "climate", "energy", "clean", "emissions", "grid", "oil", "gas", "renewable", "solar",
        "infrastructure", "disaster", "daylight", "sunshine",
    ),
    "Education, families, and communities": (
        "education", "schools", "students", "teachers", "families", "childcare", "college",
        "parents", "youth", "community",
    ),
}


def _default_attribution_note(speaker: str | None) -> str:
    who = speaker or "the speaker"
    return (
        f"An important distinction: these are {who}'s stated positions, priorities, and political or "
        "economic arguments drawn from public speeches and official releases, not independently "
        "established causal explanations of every policy outcome."
    )


_POLICY_HINT_RE = re.compile(
    r"\b(act|bill|amendment|resolution|legislation|initiative|executive order|sanctions|proposal)\b", re.IGNORECASE
)
_PRIMARY_KINDS = ("official government publication", "transcript or recording", "interview")


def _kind_of(sp: SpeechCandidateItem) -> str:
    return getattr(sp, "source_kind", None) or classify_source_kind(sp.url or "", sp.venue_or_event or "", sp.title or "")


def _default_methodology(speaker: str | None, n_sources: int, n_fulltext: int) -> str:
    who = speaker or "the politician"
    return (
        f"Sources for {who} were discovered through official government and archive APIs (Congressional Record/GovInfo, "
        "member .senate.gov/.house.gov press pages, Internet Archive, Wikisource, Federal Register), news search feeds "
        "(Google News, Bing News) and, when configured, Tavily web search. "
        f"{n_sources} items were retrieved and {n_fulltext} had their full text read and analyzed; items for which only a "
        "headline or search-result summary was available were listed but not used to infer positions. "
        "Statements by the politician (official releases, floor remarks, transcripts, interviews) are treated as primary "
        "evidence; news reports and opinion articles are used only as context and are never attributed to the politician."
    )


def _build_source_log(
    speeches: list[SpeechCandidateItem], fetched_urls: set[str]
) -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = []
    for sp in speeches[:25]:
        kind = _kind_of(sp)
        if sp.url and sp.url in fetched_urls:
            how = "Full text read and analyzed" + (
                " as primary evidence" if kind in _PRIMARY_KINDS else " as context"
            )
        elif getattr(sp, "full_text", None):
            how = "Full text provided by source and analyzed"
        else:
            how = "Listed for reference only (full text unavailable); not used to infer positions"
        log.append(
            {
                "title": sp.title,
                "url": sp.url or "",
                "date": sp.date if sp.date and sp.date != "Unknown" else None,
                "source_type": kind,
                "how_used": how,
            }
        )
    return log


def _issue_gaps(sections: list[IssueViewSection]) -> list[str]:
    covered = " ".join(s.heading.casefold() for s in sections)
    gaps = []
    for label in _ISSUE_BUCKETS:
        head = label.split(",")[0].split(" and ")[0].strip().casefold()
        if head not in covered:
            gaps.append(
                f"{label}: insufficient evidence in the retrieved sources to state a position."
            )
    return gaps


def _build_extractive_issue_sections(
    speaker: str | None,
    speeches: list[SpeechCandidateItem],
    combined_text: str,
    max_sections: int = 6,
    fetched_urls: set[str] | None = None,
    doc_texts: dict[str, str] | None = None,
) -> tuple[list[IssueViewSection], list[str]]:
    """Offline fallback: build lettered issue sections strictly from sentences in retrieved full texts."""
    who = speaker or "The speaker"
    clean = " ".join(clean_transcript_text(combined_text).split())
    sentences = [
        s.strip()
        for s in _SENTENCE_SPLIT_RE.split(clean)
        if 45 <= len(s.strip()) <= 360 and not _BOILERPLATE_RE.search(s) and "http" not in s.casefold()
    ]
    fetched = fetched_urls or set()
    docs = doc_texts or {}

    def _hits(text: str, kws: tuple[str, ...]) -> bool:
        low = text.casefold()
        return any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws)

    scored: list[tuple[int, str, list[str]]] = []
    for topic_label, kws in _ISSUE_BUCKETS.items():
        matched: list[str] = []
        for s in sentences:
            if _hits(s, kws):
                cs = s.replace('"', "").replace("\u201c", "").replace("\u201d", "").strip()
                if cs not in matched:
                    matched.append(cs)
        if matched:
            scored.append((len(matched), topic_label, matched))
    scored.sort(key=lambda x: x[0], reverse=True)

    sections: list[IssueViewSection] = []
    overall: list[str] = []
    letters = "ABCDEFGH"
    for idx, (_, topic_label, matched) in enumerate(scored[:max_sections]):
        kws = _ISSUE_BUCKETS[topic_label]
        policies = [s for s in matched if _POLICY_HINT_RE.search(s)][:3]
        args = [s for s in matched if s not in policies][:4] or matched[:3]
        evidence: list[EvidenceItem] = []
        urls: list[str] = []
        for sp in speeches:
            if sp.url not in fetched and not getattr(sp, "full_text", None):
                continue
            text = docs.get(sp.url) or getattr(sp, "full_text", None) or ""
            doc_sents = [
                x.strip()
                for x in _SENTENCE_SPLIT_RE.split(" ".join(clean_transcript_text(text).split()))
                if 45 <= len(x.strip()) <= 320 and _hits(x, kws)
            ]
            if not doc_sents:
                continue
            kind = _kind_of(sp)
            evidence.append(
                EvidenceItem(
                    date=sp.date if sp.date != "Unknown" else None,
                    source=f"{sp.venue_or_event or 'Source'} \u2014 {sp.title}",
                    source_type=kind,
                    analysis=f"In the retrieved text, {who} states: {doc_sents[0]}",
                    url=sp.url or None,
                )
            )
            if sp.url and sp.url not in urls:
                urls.append(sp.url)
            if len(evidence) >= 3:
                break
        sections.append(
            IssueViewSection(
                heading=f"{letters[idx]}. {topic_label}",
                subtitle="Most frequently discussed theme" if idx == 0 else None,
                thesis=f"{who}'s statements on {topic_label.lower()} emphasize: {matched[0]}",
                main_arguments=args,
                policies_and_legislation=policies,
                evidence=evidence,
                source_urls=urls,
            )
        )
        short_label = topic_label.split(",")[0].split(" and ")[0].strip()
        overall.append(f"{short_label}: {args[0]}")
    return sections, overall


def _extractive_philosophy(speaker: str | None, sections: list[IssueViewSection]) -> str | None:
    if not sections:
        return None
    who = speaker or "The speaker"
    topics = ", ".join(s.heading.split(". ", 1)[-1].lower() for s in sections[:3])
    return (
        f"In the retrieved material, {who}'s remarks cluster most heavily around {topics}. "
        "A fuller account of how these positions connect to a broader political philosophy requires the AI "
        "synthesis step, which was unavailable for this request."
    )


def _estimate_views_from_keyword_context(
    text: str, speaker: str | None = None, max_views: int = 6
) -> list[str]:
    """Dictionary/keyword-based view estimator.

    Finds where issue keywords appear in the transcript and summarizes the speaker's response
    in the immediately following context (same/next sentence). This avoids title/headline leakage
    and focuses on current-event/policy sections.
    """
    clean = " ".join(clean_transcript_text(text).split())
    if not clean:
        return []
    who = speaker or "The speaker"
    sentences = [
        s.strip()
        for s in _SENTENCE_SPLIT_RE.split(clean)
        if 45 <= len(s.strip()) <= 380 and not _BOILERPLATE_RE.search(s)
    ]
    if not sentences:
        return []

    estimated: list[tuple[int, int, str]] = []
    for issue, kws in _ISSUE_BUCKETS.items():
        hits = 0
        best = ""
        best_score = -1
        for idx, sent in enumerate(sentences):
            low = sent.casefold()
            matched = [kw for kw in kws if re.search(rf"\b{re.escape(kw)}\b", low)]
            if not matched:
                continue
            hits += len(matched)
            # Prefer a sentence that contains issue keywords AND a stance/action cue.
            cue_score = sum(1 for w in ("support", "oppose", "must", "should", "will", "need", "propose", "plan", "protect", "cut", "reduce", "increase", "ban", "pass") if re.search(rf"\b{w}\b", low))
            specificity = 1 if any(ch.isdigit() for ch in sent) else 0
            score = (len(set(matched)) * 3) + (cue_score * 2) + specificity
            if score > best_score:
                # Capture context after the first matched keyword; include next sentence when it adds substance.
                pos = low.find(matched[0])
                after = sent[pos:].strip(" ,;:-")
                if len(after) < 90 and idx + 1 < len(sentences):
                    nxt = sentences[idx + 1]
                    if not _BOILERPLATE_RE.search(nxt):
                        after = f"{after} {nxt}".strip()
                after_clean = after.replace('"', "").replace("â€œ", "").replace("â€", "").replace("'", "'").strip()
                best = after_clean[:280].rstrip(" ,;:-")
                best_score = score
        if best:
            # Render as a synthesized takeaway (not a quote, not a title).
            lead = best[0].lower() + best[1:] if len(best) > 1 else best
            estimated.append((hits, best_score, f"{issue}: Based on transcript passages mentioning this issue, {who}'s stated position emphasizes {lead}."))
    estimated.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [line for _, _, line in estimated[:max_views]]


def _extract_keyword_patterns(text: str, max_issues: int = 5) -> list[str]:
    """Identify recurring keywords grouped by policy issue from speech text."""
    low = text.casefold()
    if not low.strip():
        return []
    found: list[tuple[int, str]] = []
    for issue, kws in _ISSUE_BUCKETS.items():
        counts = [(kw, len(re.findall(rf"\b{re.escape(kw)}\b", low))) for kw in kws]
        hits = [(kw, c) for kw, c in counts if c > 0]
        if hits:
            hits.sort(key=lambda x: x[1], reverse=True)
            total = sum(c for _, c in hits)
            top_words = ", ".join(f"'{kw}' ({c}x)" for kw, c in hits[:4])
            found.append((total, f"{issue} â€” recurring terms: {top_words}"))
    found.sort(key=lambda x: x[0], reverse=True)
    return [line for _, line in found[:max_issues]]


def _extract_relevant_passages(text: str, *, topic: str | None = None, max_chars: int = 12000) -> str:
    """Dictionary-based selector: keep passages around current-event/policy keywords.

    This focuses summarization on sections where the speaker addresses issues (the response
    around keyword mentions), instead of titles/navigation/boilerplate.
    """
    clean = " ".join(clean_transcript_text(text).split())
    if not clean:
        return ""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if not sentences:
        return clean[:max_chars]

    wanted: list[str] = []
    if topic:
        wanted = [w for w in _WORD_RE.findall(topic.casefold()) if w not in _STOPWORDS and len(w) > 2]
    keywords: set[str] = set(wanted)
    for kws in _ISSUE_BUCKETS.values():
        keywords.update(kws)

    picked_idx: list[int] = []
    seen: set[int] = set()
    for i, sent in enumerate(sentences):
        low = sent.casefold()
        if _BOILERPLATE_RE.search(sent):
            continue
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in keywords):
            # include previous/next sentences for local context (the response after mentioning the term)
            for j in (i - 1, i, i + 1, i + 2):
                if 0 <= j < len(sentences) and j not in seen:
                    s = sentences[j].strip()
                    if 35 <= len(s) <= 500 and not _BOILERPLATE_RE.search(s):
                        seen.add(j)
                        picked_idx.append(j)
    if not picked_idx:
        return clean[:max_chars]

    picked_idx.sort()
    out: list[str] = []
    total = 0
    for i in picked_idx:
        s = sentences[i]
        if total + len(s) + 1 > max_chars:
            break
        out.append(s)
        total += len(s) + 1
    return " ".join(out)


def _coerce_summary_payload(raw: dict[str, Any], schema: type[Any]) -> dict[str, Any]:
    """Normalize minor LLM JSON quirks (null lists, unknown enum values) before Pydantic validation."""
    data = dict(raw)
    valid_kinds = {"verifiable_fact_claim", "policy_proposal", "opinion_or_rhetoric"}
    valid_src_types = {"official_record", "news", "speech_or_statement", "web"}

    for list_field in (
        "overall_positions",
        "evidence_gaps",
        "keyword_patterns",
        "current_event_views",
        "main_themes",
        "policy_proposals",
        "evolution_or_consistency",
        "omissions_and_caveats",
    ):
        val = data.get(list_field)
        if val is None:
            data[list_field] = []
        elif isinstance(val, str):
            data[list_field] = [val] if val.strip() else []
        elif isinstance(val, list):
            data[list_field] = [str(x).strip() for x in val if x is not None and str(x).strip()]

    raw_sections = data.get("issue_sections")
    norm_sections: list[dict[str, Any]] = []
    letters = "ABCDEFGHIJ"
    if isinstance(raw_sections, list):
        for idx, sec in enumerate(raw_sections):
            if not isinstance(sec, dict):
                continue
            heading = str(sec.get("heading") or sec.get("topic") or "").strip()
            thesis = str(sec.get("thesis") or sec.get("summary") or "").strip()
            if not heading and not thesis:
                continue
            if heading and not re.match(r"^[A-Z]\.\s+", heading):
                heading = f"{letters[idx % len(letters)]}. {heading}"
            raw_args = sec.get("main_arguments") or sec.get("arguments") or []
            if isinstance(raw_args, str):
                raw_args = [raw_args]
            args = [str(a).strip() for a in raw_args if a is not None and str(a).strip()]
            raw_ex = sec.get("dated_examples") or sec.get("examples") or []
            if isinstance(raw_ex, str):
                raw_ex = [raw_ex]
            examples = [str(e).strip() for e in raw_ex if e is not None and str(e).strip()]
            raw_urls = sec.get("source_urls") or []
            if isinstance(raw_urls, str):
                raw_urls = [raw_urls]
            urls = [str(u).strip() for u in raw_urls if u is not None and str(u).strip()]
            raw_pol = sec.get("policies_and_legislation") or sec.get("policies") or []
            if isinstance(raw_pol, str):
                raw_pol = [raw_pol]
            policies = [str(x).strip() for x in raw_pol if x is not None and str(x).strip()]
            norm_ev: list[dict[str, Any]] = []
            for ev in sec.get("evidence") or []:
                if isinstance(ev, str) and ev.strip():
                    norm_ev.append({"source": "Retrieved source", "analysis": ev.strip()})
                elif isinstance(ev, dict) and (ev.get("analysis") or ev.get("statement")):
                    norm_ev.append(
                        {
                            "date": str(ev["date"]) if ev.get("date") else None,
                            "source": str(ev.get("source") or ev.get("venue") or "Retrieved source"),
                            "source_type": str(ev["source_type"]) if ev.get("source_type") else None,
                            "analysis": str(ev.get("analysis") or ev.get("statement")),
                            "url": str(ev["url"]) if ev.get("url") else None,
                        }
                    )
            norm_sections.append(
                {
                    "heading": heading or f"{letters[idx % len(letters)]}. Policy Views",
                    "subtitle": str(sec["subtitle"]).strip() if sec.get("subtitle") else None,
                    "thesis": thesis or (args[0] if args else heading),
                    "main_arguments": args,
                    "policies_and_legislation": policies,
                    "evidence": norm_ev,
                    "dated_examples": examples,
                    "source_urls": urls,
                }
            )
    data["issue_sections"] = norm_sections

    norm_log: list[dict[str, Any]] = []
    for entry in data.get("source_log") or []:
        if isinstance(entry, dict) and (entry.get("title") or entry.get("url")):
            norm_log.append(
                {
                    "title": str(entry.get("title") or entry.get("url")),
                    "url": str(entry.get("url") or ""),
                    "date": str(entry["date"]) if entry.get("date") else None,
                    "source_type": str(entry["source_type"]) if entry.get("source_type") else None,
                    "how_used": str(entry["how_used"]) if entry.get("how_used") else None,
                }
            )
    data["source_log"] = norm_log
    for text_field in ("philosophy_synthesis", "methodology"):
        v = data.get(text_field)
        data[text_field] = str(v).strip() if v and str(v).strip() else None

    speaker_name = str(data.get("speaker") or "").strip() or None
    if not data.get("attribution_note") or not str(data.get("attribution_note")).strip():
        data["attribution_note"] = _default_attribution_note(speaker_name)
    else:
        data["attribution_note"] = str(data["attribution_note"]).strip()

    raw_claims = data.get("claims_and_quotes")
    norm_claims: list[dict[str, Any]] = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if isinstance(item, str) and item.strip():
                norm_claims.append({"claim": item.strip(), "kind": "verifiable_fact_claim"})
            elif isinstance(item, dict) and item.get("claim"):
                kind = str(item.get("kind") or "verifiable_fact_claim").strip()
                if kind not in valid_kinds:
                    kind = "policy_proposal" if "polic" in kind or "propos" in kind else (
                        "opinion_or_rhetoric" if "opin" in kind or "rhet" in kind else "verifiable_fact_claim"
                    )
                norm_claims.append(
                    {
                        "claim": str(item["claim"]),
                        "kind": kind,
                        "quote": str(item["quote"]) if item.get("quote") else None,
                        "verification_context": str(item["verification_context"]) if item.get("verification_context") else None,
                        "source_url": str(item["source_url"]) if item.get("source_url") else None,
                    }
                )
    data["claims_and_quotes"] = norm_claims

    raw_sources = data.get("sources")
    norm_sources: list[dict[str, Any]] = []
    if isinstance(raw_sources, list):
        for s in raw_sources:
            if isinstance(s, dict) and (s.get("title") or s.get("url")):
                stype = str(s.get("source_type") or "speech_or_statement").strip()
                if stype not in valid_src_types:
                    stype = "news" if "news" in stype or "article" in stype else "speech_or_statement"
                norm_sources.append(
                    {
                        "title": str(s.get("title") or "Source"),
                        "url": str(s.get("url") or ""),
                        "date": str(s["date"]) if s.get("date") else None,
                        "source_type": stype,
                    }
                )
    data["sources"] = norm_sources

    if schema is BroadSpeechSummary:
        if not data.get("speaker"):
            data["speaker"] = "Politician"
        if data.get("speeches_covered") is None:
            data["speeches_covered"] = []
    if not data.get("overview"):
        data["overview"] = "Summary generated from retrieved speech records."
    return data


class ServiceError(Exception):
    """Domain error carrying an HTTP-compatible status code and user-safe message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def resolve_db_path() -> Path:
    custom = get_secret("CIVIC_DB_PATH")
    if custom:
        return Path(custom)
    candidate = BASE_DIR / "cache.db"
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        probe = BASE_DIR / ".write_probe"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        return Path(tempfile.gettempdir()) / "civicbrief_cache.db"


class AsyncLoopRunner:
    """Dedicated background event loop thread so Streamlit reruns reuse pooled async clients."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._active_futures: dict[str, set[concurrent.futures.Future[Any]]] = {}
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="civic-async")
        self._thread.start()
        self._ready.wait()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run(
        self,
        coro: Coroutine[Any, Any, T],
        timeout: float = 180.0,
        *,
        tag: str | None = None,
    ) -> T:
        key = tag or "__default__"
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        with self._lock:
            self._active_futures.setdefault(key, set()).add(future)
        try:
            return future.result(timeout=timeout)
        finally:
            with self._lock:
                bucket = self._active_futures.get(key)
                if bucket is not None:
                    bucket.discard(future)
                    if not bucket:
                        self._active_futures.pop(key, None)

    def cancel(self, tag: str | None = None) -> int:
        """Cancel in-flight async tasks for a given tag (or all tags when tag is None)."""
        with self._lock:
            if tag is None:
                targets = [f for bucket in self._active_futures.values() for f in bucket]
                self._active_futures.clear()
            else:
                targets = list(self._active_futures.pop(tag, set()))
        cancelled = 0
        for fut in targets:
            if not fut.done() and fut.cancel():
                cancelled += 1
        return cancelled

    def close(self) -> None:
        self.cancel()
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()


class CivicService:
    """Shared async service orchestrating caching, retrieval, Gemini grounding, tools, and translation."""

    def __init__(self, db_path: Path | None = None) -> None:
        sync_streamlit_secrets()
        self.default_ttl = int(get_secret("CACHE_TTL_SECONDS", "3600"))
        self.cache = CacheStore(db_path or resolve_db_path())
        self.http: httpx.AsyncClient | None = None
        self.engine: CivicAgentEngine | None = None
        self.translate_client: Any | None = None
        self.translate_lock: asyncio.Lock | None = None
        self._last_groq_error: str | None = None

    async def startup(self) -> None:
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        genai_client = create_genai_client()
        max_conc = max(1, int(get_secret("MAX_CONCURRENT_LLM", "6")))
        self.engine = CivicAgentEngine(genai_client, max_concurrency=max_conc) if genai_client else None
        self.translate_lock = asyncio.Lock()

    async def shutdown(self) -> None:
        if self.http is not None:
            await self.http.aclose()
        if self.translate_client is not None:
            transport = getattr(self.translate_client, "transport", None)
            if transport and hasattr(transport, "close"):
                try:
                    await transport.close()
                except Exception:
                    pass
        self.cache.close()

    def _require_http(self) -> httpx.AsyncClient:
        if self.http is None:
            raise RuntimeError("CivicService.startup() has not been called.")
        return self.http

    def _translate_provider(self) -> str | None:
        if get_secret("GOOGLE_CLOUD_PROJECT"):
            return "cloud_translate"
        if self.engine is not None:
            return "gemini"
        return "free_translator"

    def health(self) -> dict[str, Any]:
        provider = self._translate_provider()
        model_name = (
            self.engine.search_model
            if self.engine is not None
            else get_secret("GEMINI_MODEL", "gemini-3.8-flash")
        )
        return {
            "status": "ok",
            "model": model_name,
            "gemini_configured": self.engine is not None,
            "groq_configured": bool(get_secret("GROQ_API_KEY")),
            "hf_configured": bool(get_secret("HF_TOKEN")),
            "digital_democracy_configured": bool(get_secret("DIGITAL_DEMOCRACY_API_KEY")),
            "civic_api_configured": bool(get_secret("CIVIC_API_KEY")),
            "fec_configured": bool(get_secret("FEC_API_KEY")),
            "congress_configured": bool(get_secret("CONGRESS_API_KEY")),
            "openstates_configured": bool(get_secret("OPENSTATES_API_KEY")),
            "govinfo_configured": bool(get_secret("GOVINFO_API_KEY")),
            "free_translator_configured": True,
            "translate_configured": provider is not None,
            "translate_provider": provider,
            "cache": self.cache.stats(),
        }

    async def research_candidate(self, q: CandidateQuery) -> dict[str, Any]:
        http = self._require_http()
        key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            official = await fetch_official_records(http, self.cache, q.name, q.state, q.cycle)
            result: dict[str, Any] = {
                "candidate": q.model_dump(),
                "records": official,
                "report": None,
                "notice": "Records are possible matches, not verified ballot eligibility.",
            }
            report = None
            if get_secret('GROQ_API_KEY'):
                try:
                    speech_res = await fetch_official_speeches(http, self.cache, q.name, state=q.state, office=q.office, topic=q.topic, limit=6)
                    evidence = []
                    for item in speech_res.get('speeches', [])[:4]:
                        url = item.get('url')
                        if not url:
                            continue
                        try:
                            text = await asyncio.wait_for(fetch_speech_text(http, url), timeout=15.0)
                            if len(text.strip()) >= 200:
                                evidence.append(dict(title=item.get('title'), url=url, date=item.get('date'), text=text[:2200]))
                        except Exception as exc:
                            print('[Candidate evidence]', url, type(exc).__name__)
                    prompt = 'Create a neutral CandidateReport using ONLY the supplied evidence. Attribute statements to their sources. Do not infer policy positions from party, headlines or missing evidence. Do not rank or recommend politicians. Use only supplied source URLs. Explicitly identify evidence gaps. Candidate: ' + q.model_dump_json() + '\nDocumentary evidence: ' + json.dumps(evidence, ensure_ascii=False) + '\nOfficial records: ' + json.dumps(official, ensure_ascii=False)[:4500]
                    report = await self._groq_summarize_schema(prompt, CandidateReport)
                except Exception as exc:
                    print('[Candidate Groq]', q.name, _describe_exception(exc))
            if report is None and self.engine is not None:
                try:
                    report = await asyncio.wait_for(self.engine.research_candidate(q, official), timeout=25.0)
                except Exception as exc:
                    print('[Candidate Gemini]', q.name, _describe_exception(exc))
            if report is not None:
                result['report'] = report.model_dump()
            else:
                result['notice'] += ' AI research failed; insufficient evidence or provider unavailable.'
            return result

        data, cached = await self.cache.get_or_compute(
            "candidate_research:v2", key, self.default_ttl, _compute, should_cache=lambda v: v.get('report') is not None
        )
        return {**data, "cached": cached}

    async def current_event_views(self, q: CurrentEventViewsQuery) -> dict[str, Any]:
        if self.engine is None and not get_secret("GROQ_API_KEY"):
            raise ServiceError(503, "AI API credentials not configured.")
        http = self._require_http()
        key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            official, speeches_res = await asyncio.gather(
                fetch_official_records(http, self.cache, q.politician, q.state, q.cycle),
                fetch_official_speeches(
                    http, self.cache, q.politician, state=q.state, office=q.office, topic=q.topic, limit=6
                ),
            )
            speeches = speeches_res.get("speeches") or []
            groq_prompt = (
                f"Estimate {q.politician}'s actual views on the current event/topic: '{q.topic}'.\n"
                "Method: Locate where they mention key terms related to this topic across the retrieved speeches, "
                "remarks, and records, and analyze their substantive responses immediately following those mentions "
                "to estimate their actual position (do NOT just list bare quotes or titles).\n"
                f"Query: {q.model_dump_json()}\n"
                f"Official records: {json.dumps(official, ensure_ascii=False)[:6000]}\n"
                f"Retrieved speeches/remarks on topic: {json.dumps(speeches, ensure_ascii=False)[:18000]}"
            )

            views: CurrentEventViewsReport | None = None
            gemini_err: str | None = None
            if get_secret("GROQ_API_KEY"):
                views = await self._groq_summarize_schema(groq_prompt, CurrentEventViewsReport)
            if views is None and self.engine is not None:
                try:
                    views = await asyncio.wait_for(
                        self.engine.summarize_current_event_views(q, official), timeout=25.0
                    )
                except Exception as exc:
                    gemini_err = _describe_exception(exc)
            if views is None:
                reasons = [r for r in (self._last_groq_error, gemini_err) if r]
                raise ServiceError(
                    502, f"Failed to synthesize current-event views ({'; '.join(reasons) or 'AI unavailable'})."
                )
            return {
                "query": q.model_dump(),
                "records": official,
                "views": views.model_dump(),
                "notice": "Estimated views are synthesized from responses following mentions of this topic in retrieved sources.",
            }

        data, cached = await self.cache.get_or_compute("views:v3", key, self.default_ttl, _compute)
        return {**data, "cached": cached}

    async def _groq_summarize_schema(
        self, prompt: str, schema: type[Any]
    ) -> Any | None:
        """Fast primary/backup LLM summarization via Groq API with per-model TPM-safe token budgets."""
        api_key = get_secret("GROQ_API_KEY")
        if not api_key or self.http is None:
            return None
        self._last_groq_error = None
        primary_model = get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")
        # Per-model (model_id, max_input_chars, max_output_tokens) tuned below Groq free-tier TPM limits
        # (12k TPM on llama-3.3-70b-versatile, 30k TPM on llama-4-scout, 6k TPM on llama-3.1-8b-instant).
        model_budgets: list[tuple[str, int, int]] = [
            (primary_model, 17_500, 3300),
        ]
        for fb_model, fb_chars, fb_toks in (
            ("meta-llama/llama-4-scout-17b-16e-instruct", 24_000, 2900),
            ("llama-3.1-8b-instant", 9_000, 1750),
        ):
            if all(m != fb_model for m, _, _ in model_budgets):
                model_budgets.append((fb_model, fb_chars, fb_toks))

        issue_sec_schema = (
            '"issue_sections": [{"heading": "A. Healthcare and government programs", '
            '"subtitle": "string or null", '
            '"thesis": "central position on this issue, 1-2 sentences; if sources lack evidence write exactly: Insufficient evidence in the retrieved sources to state a position.", '
            '"main_arguments": ["analytical bullet explaining an argument the politician actually made"], '
            '"policies_and_legislation": ["specific bill/policy/proposal supported or opposed"], '
            '"evidence": [{"date": "YYYY-MM-DD", "source": "venue/outlet and title", "source_type": "official government publication|transcript or recording|interview|news report|opinion article", "analysis": "what they said and what it reveals about their position (never a headline)", "url": "https://..."}], '
            '"source_urls": ["https://..."]}], '
            '"overall_positions": ["Economic policy: ..."], '
            '"philosophy_synthesis": "paragraph connecting positions across areas to the broader political philosophy", '
            '"attribution_note": "neutral note that these are stated positions/arguments, not independently established facts", '
        )

        if schema is BroadSpeechSummary:
            template = (
                '{"speaker": "string", "overview": "concise 1-paragraph executive summary of their core political views", '
                + issue_sec_schema
                + '"current_event_views": ["Topic: synthesized third-person view â€” NOT a raw quote"], '
                '"main_themes": ["string"], "policy_proposals": ["string"], '
                '"evolution_or_consistency": ["string"], '
                '"claims_and_quotes": [{"claim": "string", "kind": "verifiable_fact_claim|policy_proposal|opinion_or_rhetoric", "quote": "short verbatim quote or null"}], '
                '"omissions_and_caveats": ["string"], '
                '"sources": [{"title": "string", "url": "string", "date": "YYYY-MM-DD or null", "source_type": "speech_or_statement"}]}'
            )
        elif schema is CurrentEventViewsReport:
            template = (
                '{"politician": "string", "topic": "string", '
                '"summary": "cohesive multi-sentence synthesis of their stated arguments, proposals, and dated positions on this topic (with neutral attribution distinction)", '
                '"dated_positions": [{"statement": "synthesized position explanation (not a bare quote)", "attribution": "source, venue, and date", "kind": "stated_position", "source_url": "string or null"}], '
                '"stance_shifts_or_nuance": ["string"], '
                '"related_actions": [{"statement": "string", "attribution": "string", "kind": "fact", "source_url": "string or null"}], '
                '"missing_evidence": ["string"], '
                '"sources": [{"title": "string", "url": "string", "date": "YYYY-MM-DD or null", "source_type": "speech_or_statement"}]}'
            )
        elif schema is CandidateReport:
            template = json.dumps(CandidateReport.model_json_schema(), ensure_ascii=False)
        elif schema is ComparisonSynthesis:
            template = (
                '{"overview": "balanced paragraph comparing each politician\'s stated priorities and arguments", '
                '"shared_positions": ["string"], '
                '"issue_comparisons": [{"issue": "string", "positions": [{"politician": "string", "position": "synthesized view explaining main arguments and dated proposals (not raw quotes)", "source_urls": ["string"]}], "key_differences": "string", "evidence_gaps": "string or null"}], '
                '"record_contrasts": ["string"], "methodology_note": "string"}'
            )
        else:
            template = (
                '{"speaker": "string or null", "title": "string or null", "date": "string or null", '
                '"overview": "4-6 sentence cohesive paragraph stating their actual views and arguments", '
                + issue_sec_schema
                + '"current_event_views": ["Topic: synthesized third-person view â€” NOT a raw quote"], '
                '"main_themes": ["string"], "policy_proposals": ["string"], '
                '"claims_and_quotes": [{"claim": "string", "kind": "verifiable_fact_claim|policy_proposal|opinion_or_rhetoric", "quote": "short verbatim quote or null"}], '
                '"omissions_and_caveats": ["string"], '
                '"sources": [{"title": "string", "url": "string", "date": "YYYY-MM-DD or null", "source_type": "speech_or_statement"}]}'
            )

        fence_re = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

        for model, max_chars, max_toks in model_budgets:
            trimmed_prompt = prompt[:max_chars]
            try:
                resp = await self.http.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "max_tokens": max_toks,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a strictly neutral, non-partisan political research analyst writing a briefing. "
                                    "Organize the politician's positions into lettered policy categories. For each: state the central "
                                    "position, explain main arguments as analytical bullets, name specific bills/policies supported or opposed, "
                                    "and cite dated evidence naming the source and its type (official publication, transcript, interview, "
                                    "news report, opinion article), analyzing what the politician ACTUALLY said. "
                                    "Never repeat article headlines or search-result blurbs, never attribute a journalist's or "
                                    "columnist's opinion or headline to the politician, and never infer a position from a source that "
                                    "merely mentions them. If evidence for a category is missing, say so explicitly instead of inventing a position. "
                                    "Prefer material from the last 3-6 months. Never output navigation text or transcript noise. "
                                    "Always distinguish stated arguments from independently established facts. "
                                    "Return ONLY valid JSON matching:\n"
                                    f"{template}"
                                ),
                            },
                            {"role": "user", "content": trimmed_prompt},
                        ],
                    },
                    timeout=20.0,
                )
                if resp.status_code in (401, 403):
                    self._last_groq_error = f"Groq API key rejected (HTTP {resp.status_code})"
                    break
                if resp.status_code >= 400:
                    err_detail = ""
                    try:
                        err_detail = ((resp.json().get("error") or {}).get("message") or "")[:120]
                    except Exception:
                        err_detail = resp.text[:120]
                    self._last_groq_error = f"Groq {model} HTTP {resp.status_code}" + (f": {err_detail}" if err_detail else "")
                    continue
                raw = (resp.json()["choices"][0]["message"]["content"] or "").strip()
                cleaned = fence_re.sub("", raw).strip()
                parsed_dict = json.loads(cleaned)
                if isinstance(parsed_dict, dict):
                    if schema in (BroadSpeechSummary, SpeechSummary):
                        validated = schema.model_validate(_coerce_summary_payload(parsed_dict, schema))
                    else:
                        validated = schema.model_validate(parsed_dict)
                    self._last_groq_error = None
                    return validated
            except Exception as exc:
                self._last_groq_error = f"Groq {model} failed ({type(exc).__name__})"
                continue
        return None

    async def _hf_summarize_text(self, text: str) -> str | None:
        """Backup abstractive paragraph summarization via Hugging Face Inference (BART) when HF_TOKEN is set."""
        token = get_secret("HF_TOKEN")
        if not token or self.http is None:
            return None
        model = get_secret("HF_SUMMARIZER_MODEL", "facebook/bart-large-cnn")
        snippet = " ".join(text.split())[:3500]
        if len(snippet) < 80:
            return None
        try:
            resp = await self.http.post(
                f"https://router.huggingface.co/hf-inference/models/{model}",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "inputs": snippet,
                    "parameters": {"max_length": 220, "min_length": 60, "do_sample": False},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], dict):
                out = (data[0].get("summary_text") or "").strip()
                return out or None
        except Exception:
            return None
        return None

    @staticmethod
    def _finalize_briefing(
        summary: Any, speeches: list[SpeechCandidateItem], transcripts: list[dict[str, str]]
    ) -> None:
        """Fill deterministic briefing sections (source log, methodology, evidence gaps) the LLM may omit."""
        fetched = {t["url"] for t in transcripts if t.get("url")}
        if not getattr(summary, "source_log", None):
            summary.source_log = [SourceLogEntry(**e) for e in _build_source_log(speeches, fetched)]
        if not getattr(summary, "methodology", None):
            n_full = len(fetched) + sum(1 for sp in speeches if getattr(sp, "full_text", None) and sp.url not in fetched)
            summary.methodology = _default_methodology(getattr(summary, "speaker", None), len(speeches), n_full)
        if not getattr(summary, "evidence_gaps", None):
            summary.evidence_gaps = [
                f"{s.heading.split('. ', 1)[-1]}: insufficient evidence in the retrieved sources to state a position."
                for s in summary.issue_sections
                if s.thesis.casefold().startswith("insufficient evidence")
            ]

    def _extractive_speech_summary(
        self,
        q: SpeechSummarizeRequest,
        speech_text: str,
        *,
        provider_note: str,
        hf_paragraph: str | None = None,
    ) -> SpeechSummary:
        clean_text = clean_transcript_text(speech_text)
        sentences = _extract_viewpoint_sentences(clean_text, max_sentences=6)
        overview = hf_paragraph or _compose_views_paragraph(
            q.speaker, sentences, [q.title] if q.title else []
        )
        synthetic_items = [
            SpeechCandidateItem(
                title=q.title or "Speech",
                date=q.date or "Unknown",
                url=q.speech_url or "",
                summary_snippet=overview[:240],
            )
        ]
        sections, overall = _build_extractive_issue_sections(
            q.speaker, synthetic_items, clean_text, max_sections=5
        )
        claims = [
            SpeechClaim(
                claim=s,
                kind="policy_proposal"
                if any(w in s.casefold() for w in ("must", "should", "will", "propose", "plan", "act", "bill"))
                else "verifiable_fact_claim",
                quote=s[:200],
                source_url=q.speech_url,
            )
            for s in sentences[:5]
        ]
        sources = (
            [
                AttributedSource(
                    title=q.title or "Speech Source",
                    url=q.speech_url,
                    date=q.date,
                    source_type="speech_or_statement",
                )
            ]
            if q.speech_url
            else []
        )
        return SpeechSummary(
            speaker=q.speaker,
            title=q.title,
            date=q.date,
            overview=overview,
            issue_sections=sections,
            overall_positions=overall,
            attribution_note=_default_attribution_note(q.speaker),
            keyword_patterns=_extract_keyword_patterns(clean_text),
            current_event_views=_estimate_views_from_keyword_context(clean_text, q.speaker),
            main_themes=[s[:140] for s in sentences[:4]],
            policy_proposals=[c.claim for c in claims if c.kind == "policy_proposal"][:4],
            claims_and_quotes=claims,
            omissions_and_caveats=[provider_note],
            sources=sources,
        )

    def _extractive_broad_summary(
        self,
        q: BroadSpeechSummaryRequest,
        speeches: list[SpeechCandidateItem],
        transcripts: list[dict[str, str]],
        *,
        provider_note: str,
        hf_paragraph: str | None = None,
    ) -> BroadSpeechSummary:
        ordered = sort_speeches_newest_first(speeches)
        combined_text = clean_transcript_text(
            "\n".join(
                (t.get("full_text") or t.get("excerpt") or "")
                for t in transcripts
                if (t.get("full_text") or t.get("excerpt"))
            )
        )
        # Use only real transcript/full-text for extractive analysis.
        # Titles/snippets are metadata and often news headlines; never treat them as the speaker's views.
        rich_text = combined_text
        sentences = _extract_viewpoint_sentences(rich_text, max_sentences=6)
        overview = hf_paragraph or _compose_views_paragraph(
            q.speaker, sentences, [s.title for s in ordered if s.title]
        )
        fetched_urls = {t["url"] for t in transcripts if t.get("url")}
        doc_texts = {t["url"]: (t.get("full_text") or "") for t in transcripts if t.get("url")}
        sections, overall = _build_extractive_issue_sections(
            q.speaker, ordered, combined_text, max_sections=6,
            fetched_urls=fetched_urls, doc_texts=doc_texts,
        )
        url_by_excerpt = [
            (clean_transcript_text(t.get("full_text") or t.get("excerpt") or ""), t.get("url"))
            for t in transcripts
        ]

        def _find_url(sent: str) -> str | None:
            for ex, u in url_by_excerpt:
                if sent[:40] in ex:
                    return u
            return ordered[0].url if ordered and ordered[0].url else None

        claims = [
            SpeechClaim(
                claim=s,
                kind="policy_proposal"
                if any(w in s.casefold() for w in ("must", "should", "will", "propose", "plan", "act", "bill"))
                else "verifiable_fact_claim",
                quote=s[:200],
                source_url=_find_url(s),
            )
            for s in sentences[:5]
        ]
        if not claims and sentences:
            claims = [
                SpeechClaim(
                    claim=s,
                    kind="verifiable_fact_claim",
                    source_url=_find_url(s),
                )
                for s in sentences[:5]
            ]
        # Do not fabricate "claims" from titles/headlines when no transcript text was available.
        sources: list[AttributedSource] = []
        seen_urls: set[str] = set()
        for s in ordered:
            if s.url and s.url not in seen_urls:
                seen_urls.add(s.url)
                sources.append(
                    AttributedSource(
                        title=s.title,
                        url=s.url,
                        date=s.date if s.date != "Unknown" else None,
                        source_type="speech_or_statement",
                    )
                )
        main_themes = [sec.heading.split(". ", 1)[-1] for sec in sections[:6]]
        if not main_themes and sentences:
            main_themes = [s[:140] for s in sentences[:4]]
        return BroadSpeechSummary(
            speaker=q.speaker,
            overview=overview,
            speeches_covered=ordered,
            issue_sections=sections,
            overall_positions=overall,
            attribution_note=_default_attribution_note(q.speaker),
            philosophy_synthesis=_extractive_philosophy(q.speaker, sections),
            evidence_gaps=_issue_gaps(sections),
            methodology=_default_methodology(q.speaker, len(ordered), len(fetched_urls)),
            source_log=[SourceLogEntry(**e) for e in _build_source_log(ordered, fetched_urls)],
            keyword_patterns=_extract_keyword_patterns(rich_text),
            current_event_views=_estimate_views_from_keyword_context(rich_text, q.speaker),
            main_themes=main_themes,
            policy_proposals=[c.claim for c in claims if c.kind == "policy_proposal"][:4],
            evolution_or_consistency=[],
            claims_and_quotes=claims,
            omissions_and_caveats=[provider_note],
            sources=sources,
        )

    async def summarize_speech(self, q: SpeechSummarizeRequest) -> dict[str, Any]:
        http = self._require_http()

        speech_text = q.text
        scrape_error: ServiceError | None = None
        if not speech_text and q.speech_url:
            try:
                speech_text = await fetch_speech_text(http, q.speech_url)
            except ValueError as exc:
                scrape_error = ServiceError(400, str(exc))
            except httpx.HTTPError:
                scrape_error = ServiceError(502, "Could not fetch speech URL.")
        elif not speech_text and not q.speech_url:
            scrape_error = ServiceError(400, "No speech URL provided.")

        # If we got only a tiny/empty extract, prefer grounded search fallback over a bad "summary".
        if scrape_error is None and speech_text and not q.text:
            if len(clean_transcript_text(speech_text)) < 280:
                scrape_error = ServiceError(502, "Extracted transcript text was too short to summarize reliably.")

        if scrape_error is not None:
            # "Whatever means necessary": when direct scraping fails/returns too little, auto-fallback to
            # grounded AI search if we have any identifying info and an AI provider configured.
            can_fallback = bool(q.allow_search_fallback or q.speech_url or (q.speaker and q.title))
            if not can_fallback:
                raise scrape_error
            if self.engine is None and not get_secret("GROQ_API_KEY"):
                raise scrape_error
            cache_key = f"fallback|{q.speech_url or ''}|{q.speaker or ''}|{q.title or ''}|{q.date or ''}|{q.verify_claims}|v2"

            async def _compute_fallback() -> dict[str, Any]:
                summary: SpeechSummary | None = None
                gemini_err: str | None = None
                groq_prompt = (
                    f"Summarize the public speech or essay by {q.speaker or 'the speaker'} "
                    f"(date: {q.date or 'Unknown'}, source URL: {q.speech_url or 'N/A'}). "
                    "Do NOT repeat or list titles/headlines. Write a full issue-by-issue summary of substantive views/arguments. "
                    "Use keyword-focused issue analysis (economy/costs, debt/spending, immigration/elections, foreign policy, healthcare, reform). "
                    "Focus on `issue_sections`, `overall_positions`, `claims_and_quotes`, and `current_event_views`."
                )
                # Prefer Gemini for URL-only/no-transcript cases: grounded search can recover content when scraping fails.
                if self.engine is not None:
                    try:
                        summary = await self.engine.summarize_speech_by_search(q)
                    except Exception as exc:
                        gemini_err = _describe_exception(exc)
                if summary is None and get_secret("GROQ_API_KEY"):
                    summary = await self._groq_summarize_schema(groq_prompt, SpeechSummary)
                if summary is None:
                    raise ServiceError(
                        502,
                        f"Speech summarization failed ({gemini_err or self._last_groq_error or 'No AI summarizer available'}).",
                    )
                return {
                    "summary": summary.model_dump(),
                    "char_count": 0,
                    "verified_claims": q.verify_claims,
                    "fallback_used": True,
                    "provider": "gemini" if (self.engine is not None and gemini_err is None) else "groq",
                }

            data, cached = await self.cache.get_or_compute(
                "speech:v4", cache_key, self.default_ttl, _compute_fallback
            )
            return {**data, "cached": cached}

        assert speech_text is not None
        speech_text = clean_transcript_text(speech_text)
        focus_text = _extract_relevant_passages(speech_text, max_chars=14500) or speech_text[:14500]
        digest = hashlib.sha256(speech_text.encode("utf-8")).hexdigest()
        cache_key = f"{digest}|{q.speaker or ''}|{q.title or ''}|{q.date or ''}|{q.verify_claims}|focus-v2"

        async def _compute() -> dict[str, Any]:
            gemini_err: str | None = None
            groq_prompt = (
                f"Analyze the speech/remarks transcript below by {q.speaker or 'the speaker'} "
                f"(date: {q.date or 'Unknown'}, source URL: {q.speech_url or ''}).\n"
                "IMPORTANT: Do NOT list or repeat speech/essay titles, headlines, or source names as content. "
                "Summarize the speaker's actual positions and arguments from the transcript text only.\n"
                "Method (dictionary/keyword focus): identify passages where the speaker mentions issue keywords "
                "(economy/inflation/costs, spending/debt, immigration/elections, foreign policy/security, healthcare/programs, "
                "government reform/accountability, energy, education/families). For each mentioned issue, summarize what the speaker "
                "says immediately after those mentions (their response/stance/proposal), not just that the topic appeared.\n"
                "1. Populate `issue_sections` as lettered thematic sections (A., B., C....) covering major "
                "current-event/policy topics actually addressed. For each section include:\n"
                "   - `heading`: lettered issue category (e.g. 'A. Economy, inflation, and affordability')\n"
                "   - `thesis`: 1-2 sentence synthesis of the speaker's position on that issue\n"
                "   - `main_arguments`: 3-5 bullets explaining their reasoning, proposals, and stated priorities\n"
                "   - `dated_examples`: include specific dated context from this source when available (date/venue) "
                "and avoid using article titles as evidence\n"
                "2. Populate `overall_positions` as concise labeled takeaways (e.g. 'Economic policy: ...').\n"
                "3. Populate `attribution_note` distinguishing stated political/economic arguments from independently established causal facts.\n"
                "4. Write `overview` as a cohesive 4-6 sentence executive paragraph stating substantive views/arguments; "
                "do not mention titles. Populate `claims_and_quotes` with substantive claims/quotes from the transcript.\n\n"
                f"--- RELEVANT TRANSCRIPT PASSAGES (keyword-focused extract) ---\n{focus_text}"
            )

            # Prefer Gemini when transcript is available (better synthesis). Groq is fallback.
            if self.engine is not None:
                try:
                    summary = await asyncio.wait_for(
                        self.engine.summarize_speech(q, speech_text), timeout=35.0
                    )
                    return {
                        "summary": summary.model_dump(),
                        "char_count": len(speech_text),
                        "verified_claims": q.verify_claims,
                        "provider": "gemini",
                    }
                except Exception as exc:
                    gemini_err = _describe_exception(exc)

            if get_secret("GROQ_API_KEY"):
                groq_res = await self._groq_summarize_schema(groq_prompt, SpeechSummary)
                if groq_res is not None:
                    if gemini_err:
                        groq_res.omissions_and_caveats.append(
                            f"Summarized using Groq API after Gemini error ({gemini_err})."
                        )
                    return {
                        "summary": groq_res.model_dump(),
                        "char_count": len(speech_text),
                        "verified_claims": q.verify_claims,
                        "provider": "groq",
                    }

            hf_para = await self._hf_summarize_text(speech_text)
            reasons = [r for r in (self._last_groq_error, gemini_err) if r]
            note = (
                f"Summarized from transcript via {'Hugging Face BART' if hf_para else 'extractive transcript analyzer'} "
                f"because primary AI was unavailable ({'; '.join(reasons) or 'AI not configured'})."
            )
            ext = self._extractive_speech_summary(
                q, speech_text, provider_note=note, hf_paragraph=hf_para
            )
            return {
                "summary": ext.model_dump(),
                "char_count": len(speech_text),
                "verified_claims": q.verify_claims,
                "fallback_extractive": hf_para is None,
                "backup_provider": "huggingface_bart" if hf_para else "extractive",
            }

        data, cached = await self.cache.get_or_compute(
            "speech:v7",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: not v.get("fallback_extractive"),
        )
        return {**data, "cached": cached}

    async def find_speeches(self, q: SpeechSearchRequest) -> dict[str, Any]:
        """Discover public speeches by a politician across official/public APIs and Gemini Search."""
        cache_key = q.model_dump_json()

        async def _run_official_api_search() -> dict[str, Any]:
            if self.http is None:
                return {"speeches": [], "sources_used": [], "errors": []}
            try:
                return await fetch_official_speeches(
                    self.http,
                    self.cache,
                    q.speaker,
                    state=q.state,
                    office=q.office,
                    topic=q.topic,
                    limit=q.limit,
                )
            except Exception:
                return {"speeches": [], "sources_used": [], "errors": []}

        async def _run_ai_search() -> tuple[SpeechListResult | None, str | None]:
            if self.engine is None:
                return None, None
            if not self.engine.has_healthy_model():
                return None, "Gemini temporarily in cooldown after recent 429/503"
            try:
                res = await self.engine.discover_speeches(
                    q.speaker,
                    state=q.state,
                    office=q.office,
                    topic=q.topic,
                    limit=q.limit,
                )
                return res, None
            except Exception as exc:
                return None, _describe_exception(exc)

        async def _compute() -> dict[str, Any]:
            api_task = asyncio.create_task(_run_official_api_search())
            ai_task = asyncio.create_task(_run_ai_search())
            api_res = await api_task
            api_count = len(api_res.get("speeches") or [])
            ai_wait = 5.0 if api_count >= 4 else 12.0
            try:
                ai_res, ai_err = await asyncio.wait_for(ai_task, timeout=ai_wait)
            except asyncio.TimeoutError:
                ai_task.cancel()
                ai_res = None
                ai_err = None if api_count > 0 else "Gemini search timed out"

            merged: list[SpeechCandidateItem] = []
            seen_urls: set[str] = set()
            seen_keys: set[tuple[str, str]] = set()

            def _add_item(item: SpeechCandidateItem) -> None:
                norm_url = item.url.strip().rstrip("/").casefold()
                norm_key = (" ".join(item.title.casefold().split()), (item.date or "").strip())
                if norm_url and norm_url in seen_urls:
                    return
                if norm_key in seen_keys:
                    return
                if norm_url:
                    seen_urls.add(norm_url)
                seen_keys.add(norm_key)
                merged.append(item)

            if ai_res is not None:
                for sp in ai_res.speeches:
                    _add_item(sp)

            for raw_item in api_res.get("speeches", []):
                try:
                    _add_item(SpeechCandidateItem(**raw_item))
                except Exception:
                    continue

            if not merged:
                api_errs = [e for e in (api_res.get("errors") or []) if e]
                if ai_err:
                    extra = f"; {'; '.join(api_errs)}" if api_errs else ""
                    raise ServiceError(502, f"Failed to discover speeches ({ai_err}{extra}).")
                if self.engine is None and api_errs:
                    raise ServiceError(502, f"Speech APIs unavailable ({'; '.join(api_errs)}).")
                if self.engine is None:
                    raise ServiceError(
                        503,
                        "No matching speeches in public archive APIs and Gemini API credentials are not configured.",
                    )

            ordered = sort_speeches_newest_first(merged)[: q.limit]
            sources_used = list(api_res.get("sources_used", []))
            if ai_res is not None and "Google Search" not in sources_used:
                sources_used.insert(0, "Google Search")

            notes_parts: list[str] = []
            if sources_used:
                notes_parts.append(f"Sources: {', '.join(sources_used)}.")
            elif not ordered:
                checked = ", ".join(self._active_speech_api_names())
                notes_parts.append(f"No verified speeches or essays matched across: {checked}.")
            if ai_res is not None and ai_res.notes:
                notes_parts.append(ai_res.notes)
            if ai_err and ordered:
                notes_parts.append(f"AI web search unavailable ({ai_err}); showing official/archive results.")
            elif self.engine is None and ordered:
                notes_parts.append("Gemini API not configured; showing official/archive results.")
            if api_res.get("errors") and not ordered:
                notes_parts.append(f"API notices: {'; '.join(api_res['errors'])}.")

            sources: list[AttributedSource] = list(ai_res.sources) if ai_res is not None else []
            existing_src_urls = {s.url for s in sources}
            for sp in ordered:
                if sp.url and sp.url not in existing_src_urls:
                    existing_src_urls.add(sp.url)
                    sources.append(
                        AttributedSource(
                            title=sp.title,
                            url=sp.url,
                            date=sp.date if sp.date != "Unknown" else None,
                            source_type="speech_or_statement",
                        )
                    )

            result = SpeechListResult(
                speaker=(ai_res.speaker if ai_res and ai_res.speaker else q.speaker),
                speeches=ordered,
                notes=" ".join(notes_parts).strip() or None,
                sources=sources,
            )
            return result.model_dump()

        data, cached = await self.cache.get_or_compute(
            "speech_list:v4",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: bool(v.get("speeches")),
        )
        return {**data, "cached": cached}

    async def filter_candidates_with_speeches(
        self,
        candidates: list[dict[str, Any]],
        *,
        max_check: int = 15,
    ) -> dict[str, Any]:
        """Probe speech APIs for candidates quickly and return those with available speech data."""
        http = self._require_http()
        if not candidates:
            return {
                "candidates": [],
                "checked_count": 0,
                "total_count": 0,
                "hidden_count": 0,
                "insufficient_data": True,
                "active_speech_apis": self._active_speech_api_names(),
            }

        # Prioritize current federal officials & top candidates so API checks cover key figures first.
        def _priority(cand: dict[str, Any]) -> tuple[int, str]:
            src = (cand.get("source") or "").casefold()
            rank = 0 if "congress" in src else (1 if "fec" in src else 2)
            return (rank, (cand.get("name") or "").casefold())

        def _is_congress_member(cand: dict[str, Any]) -> bool:
            src = (cand.get("source") or "").casefold()
            office_cf = (cand.get("office") or "").casefold()
            return "congress" in src or "u.s. senator" in office_cf or "u.s. representative" in office_cf

        ordered = sorted(candidates, key=_priority)
        to_check = ordered[:max_check]
        remaining_congress = [
            {
                **c,
                "speech_count": 0,
                "speech_sources": ["Google News RSS / Congress"],
            }
            for c in ordered[max_check:]
            if _is_congress_member(c)
        ]
        sem = asyncio.Semaphore(5)

        async def _probe(cand: dict[str, Any]) -> dict[str, Any] | None:
            name = (cand.get("name") or "").strip()
            if not name:
                return None
            rq = cand.get("research_query") or {}
            async with sem:
                try:
                    res = await asyncio.wait_for(
                        fetch_official_speeches(
                            http,
                            self.cache,
                            name,
                            state=rq.get("state"),
                            office=cand.get("office"),
                            limit=5,
                        ),
                        timeout=4.5,
                    )
                except Exception:
                    res = {"speeches": [], "sources_used": []}
            speeches = res.get("speeches") or []
            if speeches:
                return {
                    **cand,
                    "speech_count": len(speeches),
                    "speech_sources": res.get("sources_used") or [],
                }
            if self.engine is not None and _is_congress_member(cand):
                return {
                    **cand,
                    "speech_count": 0,
                    "speech_sources": ["Google Search (Transcripts)"],
                }
            return None

        probed = await asyncio.gather(*(_probe(c) for c in to_check))
        available = [p for p in probed if p is not None] + remaining_congress
        available.sort(
            key=lambda c: (
                -(c.get("speech_count") or 0),
                0 if "Google Search (Transcripts)" in (c.get("speech_sources") or []) else 1,
                c["name"].casefold(),
            )
        )

        return {
            "candidates": available,
            "checked_count": len(to_check) + len(remaining_congress),
            "total_count": len(candidates),
            "hidden_count": len(candidates) - len(available),
            "insufficient_data": len(available) < 3,
            "active_speech_apis": self._active_speech_api_names(),
        }

    def _active_speech_api_names(self) -> list[str]:
        names = [
            "Official .gov Press",
            "Bing News RSS",
            "Internet Archive",
            "Wikisource",
            "Google News RSS",
            "Federal Register",
        ]
        if get_secret("DIGITAL_DEMOCRACY_API_KEY"):
            names.insert(0, "Digital Democracy")
        if get_secret("GOVINFO_API_KEY"):
            names.insert(0, "GovInfo (CREC/CPD)")
        if self.engine is not None:
            names.append("Google Search (Transcripts)")
        return names

    async def broad_speech_summary(
        self,
        q: BroadSpeechSummaryRequest,
        speeches: list[SpeechCandidateItem] | None = None,
    ) -> dict[str, Any]:
        """Generate a Broad Summary reading full speech/essay texts for a politician."""
        http = self._require_http()

        if speeches is None:
            discovered = await self.find_speeches(
                SpeechSearchRequest(
                    speaker=q.speaker,
                    state=q.state,
                    office=q.office,
                    topic=q.topic,
                    limit=12,
                )
            )
            speeches = [SpeechCandidateItem(**s) for s in discovered.get("speeches", [])]

        if not speeches:
            raise ServiceError(404, f"No public speeches found for {q.speaker}.")

        cache_key = f"{q.model_dump_json()}|{','.join(s.url for s in speeches)}"

        def _fulltext_priority(item: SpeechCandidateItem) -> int:
            ft = getattr(item, "full_text", None)
            if ft and len(ft) >= 100:
                return 0
            u = (item.url or "").casefold()
            if not u or "news.google.com/rss/articles/" in u:
                return 4
            if ".senate.gov/" in u or ".house.gov/" in u or "govinfo.gov/" in u or "wikisource.org/" in u:
                return 1
            if ".gov/" in u or "archive.org/details/" in u:
                return 2
            return 2

        async def _fetch_one(item: SpeechCandidateItem) -> dict[str, str] | None:
            ft = getattr(item, "full_text", None)
            if ft and len(ft.strip()) >= 80:
                return {
                    "title": item.title,
                    "date": item.date,
                    "url": item.url,
                    "full_text": clean_transcript_text(ft)[:2400],
                }
            url = (item.url or "").strip()
            if not url:
                return None
            try:
                txt = await asyncio.wait_for(fetch_speech_text(http, url), timeout=30.0)
                cleaned = clean_transcript_text(txt)
                if len(cleaned) < 80:
                    return None
                return {"title": item.title, "date": item.date, "url": url, "full_text": cleaned[:2400]}
            except Exception as exc:
                print("[Speech retrieval]", url, type(exc).__name__, str(exc))
                return None

        async def _compute() -> dict[str, Any]:
            prioritized = sorted(speeches, key=_fulltext_priority)
            fetched = await asyncio.gather(*(_fetch_one(s) for s in prioritized[:12]))
            transcripts = [f for f in fetched if f is not None]
            fetched_urls_all = {t["url"] for t in transcripts if t.get("url")}
            gemini_err: str | None = None
            ordered = sort_speeches_newest_first(speeches)
            speech_meta = [
                {
                    "date": s.date,
                    "venue": s.venue_or_event,
                    "url": s.url,
                    "kind": _kind_of(s),
                    "snippet_only": not (s.url in fetched_urls_all or getattr(s, "full_text", None)),
                }
                for s in ordered[:12]
            ]
            # Keyword-focused extracts: locate issue mentions and include the surrounding response.
            focused_transcripts = []
            for t in transcripts:
                ft = t.get("full_text") or ""
                focused = _extract_relevant_passages(ft, topic=q.topic, max_chars=1800) if ft else ""
                if focused:
                    focused_transcripts.append(
                        {
                            "date": t.get("date"),
                            "url": t.get("url"),
                            "relevant_passages": focused,
                        }
                    )
            topic_line = f"Focus especially on: {q.topic}.\n" if q.topic else ""
            groq_prompt = (
                f"Write a neutral political research briefing on {q.speaker} from the source material below.\n"
                f"{topic_line}"
                "IMPORTANT: Do NOT produce a list of speech/essay titles or headlines. Do NOT repeat source titles in the overview/themes. "
                "Synthesize what the speaker actually said (positions, arguments, proposals) from the relevant passages.\n"
                "Method (dictionary/keyword focus): for each major current-event/policy issue keyword area present "
                "(economy/inflation/affordability, spending/debt, immigration/elections, foreign policy/security, healthcare/programs, "
                "government reform/accountability, energy, education/families), locate the speaker's response around those mentions and summarize it.\n"
                "Fields to populate:\n"
                "- `overview`: one concise executive paragraph naming major priorities/arguments (no titles).\n"
                "- `issue_sections`: lettered categories (A., B., ...) by issue area. For each: `thesis` = central position; "
                "`main_arguments` = 3-5 analytical bullets; `policies_and_legislation` = specific bills/policies/proposals supported or opposed; "
                "`evidence` = 1-3 items each with date, source (venue/outlet), source_type, an `analysis` of what the politician actually said and what it reveals, and url. "
                "Do not use titles/headlines as evidence. If texts lack evidence for a category, set thesis exactly "
                "'Insufficient evidence in the retrieved sources to state a position.' and leave content empty.\n"
                "- `overall_positions`: 4-6 'Label: priority' items; `philosophy_synthesis`: paragraph connecting positions; `attribution_note`.\n"
                "Rules: Treat politician's own words as primary evidence; news only as context. No headline/title copying. No journalist-opinion attribution. "
                "Do not infer positions from 'snippet only' items. Prefer most recent material. Avoid repeating points.\n\n"
                f"Source metadata ({len(speech_meta)}; no titles included):\n{json.dumps(speech_meta, ensure_ascii=False)[:3200]}\n\n"
                f"Keyword-focused relevant passages ({len(focused_transcripts)}):\n{json.dumps(focused_transcripts, ensure_ascii=False)[:12600]}"
            )

            # Prefer Gemini for broad synthesis when available (better long-context synthesis). Groq fallback.
            if self.engine is not None:
                try:
                    summary = await asyncio.wait_for(
                        self.engine.summarize_all_speeches(
                            q.speaker,
                            speeches,
                            transcripts=transcripts,
                            topic=q.topic,
                            verify_claims=q.verify_claims,
                        ),
                        timeout=35.0,
                    )
                    self._finalize_briefing(summary, ordered, transcripts)
                    return {
                        "summary": summary.model_dump(),
                        "speeches_count": len(speeches),
                        "transcripts_fetched": len(transcripts),
                        "verified_claims": q.verify_claims,
                        "provider": "gemini",
                    }
                except Exception as exc:
                    gemini_err = _describe_exception(exc)

            if get_secret("GROQ_API_KEY"):
                groq_res = await self._groq_summarize_schema(groq_prompt, BroadSpeechSummary)
                if groq_res is not None:
                    groq_res.speeches_covered = sort_speeches_newest_first(
                        groq_res.speeches_covered or ordered
                    )
                    self._finalize_briefing(groq_res, ordered, transcripts)
                    if gemini_err:
                        groq_res.omissions_and_caveats.append(
                            f"Synthesized via Groq API after Gemini error ({gemini_err})."
                        )
                    return {
                        "summary": groq_res.model_dump(),
                        "speeches_count": len(speeches),
                        "transcripts_fetched": len(transcripts),
                        "verified_claims": q.verify_claims,
                        "provider": "groq",
                    }

            combined_for_hf = "\n".join(
                t.get("full_text") or t.get("excerpt") or "" for t in transcripts
            )
            hf_para = await self._hf_summarize_text(combined_for_hf) if combined_for_hf else None
            reasons = [r for r in (self._last_groq_error, gemini_err) if r]
            note = (
                f"Generated via {'Hugging Face BART' if hf_para else 'extractive transcript summarizer'} "
                f"because primary AI was unavailable ({'; '.join(reasons) or 'AI not configured'})."
            )
            ext = self._extractive_broad_summary(
                q, speeches, transcripts, provider_note=note, hf_paragraph=hf_para
            )
            return {
                "summary": ext.model_dump(),
                "speeches_count": len(speeches),
                "transcripts_fetched": len(transcripts),
                "verified_claims": q.verify_claims,
                "fallback_extractive": hf_para is None,
                "backup_provider": "huggingface_bart" if hf_para else "extractive",
            }

        data, cached = await self.cache.get_or_compute(
            "speech_broad:v11",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("transcripts_fetched", 0) > 0 and not v.get("fallback_extractive"),
        )
        return {**data, "cached": cached}

    async def compare_politicians(self, q: ComparisonRequest) -> dict[str, Any]:
        topic_suffix = ', '.join(q.topics) if q.topics else ''
        queries = [c.model_copy(update=dict(topic=topic_suffix)) if topic_suffix else c for c in q.candidates]

        results = list(await asyncio.gather(*(self.research_candidate(c) for c in queries)))

        comparison = None
        if self.engine is not None or get_secret("GROQ_API_KEY"):
            comp_key = q.model_dump_json()

            async def _compute_comparison() -> dict[str, Any]:
                http = self._require_http()
                # Also attach recent speeches for each candidate so comparisons estimate views from speech responses.
                speech_lists = await asyncio.gather(
                    *(
                        fetch_official_speeches(
                            http,
                            self.cache,
                            r["candidate"]["name"],
                            state=r["candidate"].get("state"),
                            office=r["candidate"].get("office"),
                            topic=", ".join(q.topics) if q.topics else None,
                            limit=5,
                        )
                        for r in results
                    )
                )
                bundles = [
                    {
                        "candidate": r["candidate"],
                        "records": r["records"],
                        "report": r["report"],
                        "recent_speeches": sl.get("speeches", []),
                    }
                    for r, sl in zip(results, speech_lists)
                ]
                if get_secret("GROQ_API_KEY"):
                    topic_str = ", ".join(q.topics) if q.topics else "major policy areas and current events"
                    groq_cmp_prompt = (
                        f"Create a balanced, side-by-side ComparisonSynthesis across these politicians on: {topic_str}.\n"
                        "For each topic, examine each politician's responses immediately after mentioning key terms "
                        "related to that topic in their reports and speeches to estimate their actual view "
                        "(write synthesized third-person viewpoint explanations, not raw quotes).\n"
                        'Use only supplied evidence and source URLs. Apply identical criteria to every politician. Do not rank, score or recommend anyone. Do not infer positions from headlines, party affiliation or missing evidence. Explicitly report evidence gaps. '
                        f"Candidate bundles: {json.dumps(bundles, ensure_ascii=False)[:15500]}"
                    )
                    groq_synth = await self._groq_summarize_schema(groq_cmp_prompt, ComparisonSynthesis)
                    if groq_synth is not None:
                        return groq_synth.model_dump()
                if self.engine is not None:
                    synth = await asyncio.wait_for(
                        self.engine.compare_politicians(bundles, q.topics), timeout=25.0
                    )
                    return synth.model_dump()
                raise RuntimeError("No comparison summarizer available")

            try:
                comparison, _ = await self.cache.get_or_compute(
                    "compare:v5", comp_key, self.default_ttl, _compute_comparison
                )
            except Exception as exc:
                print('[Comparison error]', _describe_exception(exc))
                comparison = None

        response: dict[str, Any] = {
            "candidates": results,
            "comparison": comparison,
            "topics": q.topics,
        }
        if len(results) == 2:
            response["left"] = results[0]
            response["right"] = results[1]
        return response

    async def list_elections(self) -> dict[str, Any]:
        return await fetch_civic_elections(self._require_http(), self.cache)

    async def list_state_cities(self, state: str) -> list[str]:
        return await fetch_state_cities(self._require_http(), self.cache, state)

    async def list_state_candidates(self, state: str) -> dict[str, Any]:
        """List candidates & officials in a state from FEC/Congress/OpenStates (or grounded search fallback)."""
        st = state.strip().upper()
        http = self._require_http()
        res = await fetch_state_candidates(http, self.cache, st)
        if res.get("candidates") or self.engine is None:
            return {**res, "cached": False}

        async def _load_fallback() -> dict[str, Any]:
            assert self.engine is not None
            try:
                found = await self.engine.discover_state_candidates(st, res.get("state_name", st))
            except Exception:
                return res
            import datetime as _dt

            cycle = _dt.date.today().year
            if cycle % 2 == 1:
                cycle += 1
            cands = [
                {
                    "name": c.name,
                    "party": c.party,
                    "office": c.office,
                    "source": c.source or "Google Search",
                    "url": c.url,
                    "research_query": {
                        "name": c.name,
                        "state": st,
                        "cycle": cycle,
                        "office": c.office,
                    },
                }
                for c in sorted(found.candidates, key=lambda x: x.name.casefold())
            ]
            return {
                "state": st,
                "state_name": res.get("state_name", st),
                "candidates": cands,
                "sources_used": ["Google Search"] if cands else [],
            }

        data, cached = await self.cache.get_or_compute(
            "state:candidates_fallback",
            st,
            self.default_ttl,
            _load_fallback,
            should_cache=lambda v: bool(v.get("candidates")),
        )
        return {**data, "cached": cached}

    async def ballot_lookup(self, q: BallotQuery) -> dict[str, Any]:
        return await fetch_ballot(
            self._require_http(),
            self.cache,
            address=q.address,
            city=q.city,
            state=q.state,
            election_id=q.election_id,
        )

    # --- Adapted Legislative / Official Records & Assistant Methods ---

    async def ask_civic_assistant(self, q: CivicAssistantRequest) -> dict[str, Any]:
        if self.engine is None:
            raise ServiceError(503, "Gemini API credentials not configured.")
        try:
            res = await self.engine.ask_civic_question(
                q.question,
                history=q.history,
                target_language=q.target_language,
            )
            return {**res, "cached": False}
        except Exception as exc:
            raise ServiceError(502, "Civic assistant failed to answer the question.") from exc

    async def lookup_federal_bill(self, q: FederalBillQuery) -> dict[str, Any]:
        cache_key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            info = await asyncio.to_thread(get_bill_info, q.congress, q.bill_type, q.number)
            text_res = (
                await asyncio.to_thread(get_bill_text, q.congress, q.bill_type, q.number)
                if q.include_text and info.get("status") == "success"
                else None
            )
            return {"info": info, "text": text_res}

        data, cached = await self.cache.get_or_compute(
            "records:fed_bill",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("info", {}).get("status") == "success",
        )
        return {**data, "cached": cached}

    async def search_regulations(self, q: FederalRegisterQuery) -> dict[str, Any]:
        cache_key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            return await asyncio.to_thread(
                search_federal_register, q.term, q.document_type, q.limit
            )

        data, cached = await self.cache.get_or_compute(
            "records:fed_register",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("status") == "success",
        )
        return {**data, "cached": cached}

    async def list_govinfo(self, q: GovInfoQuery) -> dict[str, Any]:
        cache_key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            return await asyncio.to_thread(
                list_recent_govinfo_packages, q.collection, q.days, q.limit
            )

        data, cached = await self.cache.get_or_compute(
            "records:govinfo",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("status") == "success",
        )
        return {**data, "cached": cached}

    async def search_state_legislation(self, q: StateBillsQuery) -> dict[str, Any]:
        cache_key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            return await asyncio.to_thread(search_state_bills, q.state, q.query, q.limit)

        data, cached = await self.cache.get_or_compute(
            "records:state_bills",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("status") == "success",
        )
        return {**data, "cached": cached}

    async def lookup_state_legislators(self, state: str, name: str = "") -> dict[str, Any]:
        cache_key = f"{state.upper()}|{name.casefold().strip()}"

        async def _compute() -> dict[str, Any]:
            return await asyncio.to_thread(find_state_legislators, state, name)

        data, cached = await self.cache.get_or_compute(
            "records:state_legislators",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("status") == "success",
        )
        return {**data, "cached": cached}

    async def lookup_fec_finances(self, name: str) -> dict[str, Any]:
        cache_key = name.casefold().strip()

        async def _compute() -> dict[str, Any]:
            search_res = await asyncio.to_thread(search_candidates, name)
            if search_res.get("status") != "success":
                return {"search": search_res, "finances": []}
            cands = search_res.get("candidates", [])[:5]
            finance_tasks = [
                asyncio.to_thread(get_candidate_finances, c["candidate_id"])
                for c in cands
                if c.get("candidate_id")
            ]
            finances = list(await asyncio.gather(*finance_tasks)) if finance_tasks else []
            return {"search": search_res, "finances": finances}

        data, cached = await self.cache.get_or_compute(
            "records:fec_finances",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: v.get("search", {}).get("status") == "success",
        )
        return {**data, "cached": cached}

    async def _cloud_translate_batch(self, project: str, texts: list[str], language: str) -> list[str]:
        from google.cloud import translate_v3

        assert self.translate_lock is not None
        async with self.translate_lock:
            if self.translate_client is None:
                self.translate_client = translate_v3.TranslationServiceAsyncClient()
            client = self.translate_client

        resp = await client.translate_text(
            request={
                "parent": f"projects/{project}/locations/global",
                "contents": texts,
                "mime_type": "text/plain",
                "target_language_code": language,
                "source_language_code": "en",
            }
        )
        return [t.translated_text for t in resp.translations]

    async def _free_translate_batch(self, texts: list[str], language: str) -> list[str]:
        results: list[str] = []
        for text in texts:
            res = await asyncio.to_thread(free_translate_text, text, language, "en")
            if res.get("status") != "success":
                raise RuntimeError(res.get("message", "Free translation failed"))
            results.append(res["translation"])
        return results

    async def translate_batch(self, texts: list[str], language: str) -> dict[str, Any]:
        if not texts:
            return {"translations": [], "provider": self._translate_provider(), "cached": True}

        project = get_secret("GOOGLE_CLOUD_PROJECT")

        # Deduplicate while preserving order and check cache per string first.
        unique_texts = list(dict.fromkeys(t for t in texts if t.strip()))
        resolved: dict[str, str] = {}
        missing: list[str] = []
        for item in unique_texts:
            hit = await self.cache.get("translate:v1", f"{language}|{item}")
            if hit is not None and "text" in hit:
                resolved[item] = hit["text"]
            else:
                missing.append(item)

        provider = self._translate_provider()
        if missing:
            translated_missing: list[str] | None = None
            if project:
                try:
                    translated_missing = await self._cloud_translate_batch(
                        project, missing, language
                    )
                    provider = "cloud_translate"
                except Exception:
                    translated_missing = None

            if translated_missing is None and self.engine is not None:
                try:
                    # Chunk into <=40 strings per call to stay well within structured output limits.
                    translated_missing = []
                    for i in range(0, len(missing), 40):
                        chunk = missing[i : i + 40]
                        translated_missing.extend(
                            await self.engine.translate_batch(chunk, language)
                        )
                    provider = "gemini"
                except Exception:
                    translated_missing = None

            if translated_missing is None:
                try:
                    translated_missing = await self._free_translate_batch(missing, language)
                    provider = "free_translator"
                except Exception as exc:
                    raise ServiceError(503, "Translation unavailable") from exc

            for src_text, dst_text in zip(missing, translated_missing):
                resolved[src_text] = dst_text
                await self.cache.set(
                    "translate:v1", f"{language}|{src_text}", {"text": dst_text}, TRANSLATE_TTL
                )

        return {
            "translations": [resolved.get(t, t) if t.strip() else t for t in texts],
            "provider": provider,
            "cached": len(missing) == 0,
        }

    async def translate_text(self, q: TranslationRequest) -> dict[str, Any]:
        res = await self.translate_batch([q.text], q.language)
        return {
            "text": res["translations"][0],
            "provider": res["provider"],
            "cached": res["cached"],
        }
