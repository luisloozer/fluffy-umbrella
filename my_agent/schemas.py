from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CandidateQuery(BaseModel):
    """Input criteria identifying a candidate or public official."""

    name: str = Field(min_length=2, max_length=100)
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    cycle: int | None = Field(default=None, ge=2000, le=2100)
    office: str | None = Field(default=None, min_length=2, max_length=100)
    topic: str | None = Field(
        default=None,
        min_length=2,
        max_length=200,
        description="Optional current event or policy topic to focus research on.",
    )


class ResearchQuery(BaseModel):
    """Strict contest-scoped candidate research query."""

    name: str = Field(min_length=2, max_length=100)
    state: str = Field(pattern=r"^[A-Z]{2}$")
    cycle: int = Field(ge=2000, le=2100)
    office: str = Field(min_length=2, max_length=100)
    topic: str | None = Field(default=None, min_length=2, max_length=200)

    def to_candidate_query(self) -> CandidateQuery:
        return CandidateQuery(**self.model_dump())


class CurrentEventViewsQuery(BaseModel):
    """Query for summarizing a politician's documented views on a current event or issue."""

    politician: str = Field(min_length=2, max_length=100)
    topic: str = Field(min_length=2, max_length=250)
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    cycle: int | None = Field(default=None, ge=2000, le=2100)
    office: str | None = Field(default=None, min_length=2, max_length=100)


class SpeechSummarizeRequest(BaseModel):
    """Input for summarizing a political speech from transcript text or a public URL."""

    text: str | None = Field(default=None, min_length=50, max_length=200_000)
    speech_url: str | None = Field(default=None, min_length=10, max_length=2000)
    speaker: str | None = Field(default=None, min_length=2, max_length=100)
    title: str | None = Field(default=None, min_length=2, max_length=200)
    date: str | None = Field(default=None, max_length=40)
    verify_claims: bool = Field(
        default=False,
        description="When true, runs a grounded web search to contextualize verifiable claims.",
    )
    allow_search_fallback: bool = Field(
        default=False,
        description="When true, falls back to grounded web search if the speech URL cannot be scraped.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_empty_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = dict(data)
            for k in ("text", "speech_url", "speaker", "title", "date"):
                if cleaned.get(k) == "":
                    cleaned[k] = None
            return cleaned
        return data

    @model_validator(mode="after")
    def require_text_or_url(self) -> SpeechSummarizeRequest:
        if not self.text and not self.speech_url and not (self.allow_search_fallback and self.speaker and self.title):
            raise ValueError("Provide either speech 'text' or 'speech_url'.")
        return self


class SpeechSearchRequest(BaseModel):
    """Search for public speeches by a politician, ordered most recent to oldest."""

    speaker: str = Field(min_length=2, max_length=100)
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    office: str | None = Field(default=None, min_length=2, max_length=100)
    topic: str | None = Field(default=None, min_length=2, max_length=200)
    limit: int = Field(default=12, ge=1, le=25)

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = dict(data)
            speaker = cleaned.get("speaker")
            if isinstance(speaker, str):
                cleaned["speaker"] = speaker.strip()[:100]
            office = cleaned.get("office")
            if isinstance(office, str):
                office = office.strip()
                cleaned["office"] = office[:100] if len(office) >= 2 else None
            topic = cleaned.get("topic")
            if isinstance(topic, str):
                topic = topic.strip()
                cleaned["topic"] = topic[:200] if len(topic) >= 2 else None
            state = cleaned.get("state")
            if isinstance(state, str):
                state = state.strip().upper()
                cleaned["state"] = state if len(state) == 2 else None
            return cleaned
        return data


class BroadSpeechSummaryRequest(BaseModel):
    """Produce a Broad Summary across all discovered public speeches for a politician."""

    speaker: str = Field(min_length=2, max_length=100)
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    office: str | None = Field(default=None, min_length=2, max_length=100)
    topic: str | None = Field(default=None, min_length=2, max_length=200)
    verify_claims: bool = Field(default=False)


class ComparisonRequest(BaseModel):
    """Compare two or more politicians side-by-side, optionally focused on specific topics.

    Also accepts legacy `{left, right}` payloads for backward compatibility.
    """

    candidates: list[CandidateQuery] = Field(min_length=2, max_length=4)
    topics: list[str] = Field(default_factory=list, max_length=8)
    same_contest_only: bool = Field(
        default=False,
        description="When true, validates that all candidates share state, office, and cycle.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_pair(cls, data: Any) -> Any:
        if isinstance(data, dict) and "candidates" not in data and "left" in data and "right" in data:
            return {
                "candidates": [data["left"], data["right"]],
                "topics": data.get("topics", []),
                "same_contest_only": data.get("same_contest_only", True),
            }
        return data

    @model_validator(mode="after")
    def validate_candidates(self) -> ComparisonRequest:
        names = [c.name.casefold().strip() for c in self.candidates]
        if len(set(names)) != len(names):
            raise ValueError("Select distinct politicians to compare.")
        if self.same_contest_only:
            contests = {
                (
                    c.state or "",
                    (c.office or "").casefold().strip(),
                    c.cycle or 0,
                )
                for c in self.candidates
            }
            if len(contests) > 1 or any(
                not c.state or not c.office or not c.cycle for c in self.candidates
            ):
                raise ValueError(
                    "All candidates must share state, office, and cycle when same_contest_only=true."
                )
        return self


class BallotQuery(BaseModel):
    address: str | None = Field(default=None, min_length=5, max_length=300)
    city: str | None = Field(default=None, min_length=2, max_length=120)
    state: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    election_id: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def require_address_or_city_state(self) -> BallotQuery:
        if not self.address and not (self.city and self.state):
            raise ValueError("Provide either a street address or both city and state.")
        return self


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=30_000)
    language: str = Field(pattern=r"^[a-z]{2}(-[A-Z]{2})?$")


class TranslationBatch(BaseModel):
    translations: list[str] = Field(
        description="Translated strings in the exact same order and length as the input list."
    )


# --- Adapted Civic Records & Assistant Schemas ---


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class CivicAssistantRequest(BaseModel):
    """Question for the tool-using civic records & legislative assistant."""

    question: str = Field(min_length=2, max_length=5_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    target_language: str | None = Field(default=None, pattern=r"^[a-z]{2}(-[A-Z]{2})?$")


class FederalBillQuery(BaseModel):
    congress: int = Field(ge=93, le=200, default=119)
    bill_type: Literal["hr", "s", "hjres", "sjres", "hconres", "sconres", "hres", "sres"] = "hr"
    number: int = Field(ge=1)
    include_text: bool = True


class FederalRegisterQuery(BaseModel):
    term: str = Field(min_length=2, max_length=200)
    document_type: Literal["", "RULE", "PRORULE", "NOTICE", "PRESDOCU"] = ""
    limit: int = Field(default=5, ge=1, le=20)


class GovInfoQuery(BaseModel):
    collection: str = Field(default="BILLS", min_length=2, max_length=20)
    days: int = Field(default=7, ge=1, le=365)
    limit: int = Field(default=10, ge=1, le=50)


class StateBillsQuery(BaseModel):
    state: str = Field(pattern=r"^[A-Za-z]{2}$")
    query: str = Field(min_length=2, max_length=200)
    limit: int = Field(default=5, ge=1, le=20)


# --- Structured LLM Output Schemas ---


class AttributedSource(BaseModel):
    title: str
    url: str
    date: str | None = None
    source_type: Literal["official_record", "news", "speech_or_statement", "web"] = "web"


class AttributedStatement(BaseModel):
    statement: str
    attribution: str = Field(description="Who/which source stated or documented this, and when.")
    kind: Literal["fact", "stated_position", "unverified_claim"] = "stated_position"
    source_url: str | None = None


class CandidateReport(BaseModel):
    identity_note: str = Field(
        description="Clarifies matched identity and flags any ambiguity across sources."
    )
    background: list[AttributedStatement] = Field(default_factory=list)
    policies: list[AttributedStatement] = Field(default_factory=list)
    current_event_views: list[AttributedStatement] = Field(default_factory=list)
    public_record: list[AttributedStatement] = Field(default_factory=list)
    feasibility_and_authority: list[str] = Field(
        default_factory=list,
        description="Notes on office authority limits and missing cost/implementation evidence.",
    )
    missing_evidence: list[str] = Field(default_factory=list)
    sources: list[AttributedSource] = Field(default_factory=list)


class CurrentEventViewsReport(BaseModel):
    politician: str
    topic: str
    summary: str
    dated_positions: list[AttributedStatement] = Field(default_factory=list)
    stance_shifts_or_nuance: list[str] = Field(default_factory=list)
    related_actions: list[AttributedStatement] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    sources: list[AttributedSource] = Field(default_factory=list)


class SpeechClaim(BaseModel):
    claim: str
    kind: Literal["verifiable_fact_claim", "policy_proposal", "opinion_or_rhetoric"]
    quote: str | None = None
    verification_context: str | None = None
    source_url: str | None = None


class EvidenceItem(BaseModel):
    date: str | None = None
    source: str = Field(description="Venue/outlet and title of the original statement or source.")
    source_type: str | None = Field(
        default=None,
        description="official government publication | transcript or recording | interview | news report | opinion article",
    )
    analysis: str = Field(
        description="What the politician actually said or did and what it reveals about their position (not a headline)."
    )
    url: str | None = None


class SourceLogEntry(BaseModel):
    title: str
    url: str = ""
    date: str | None = None
    source_type: str | None = None
    how_used: str | None = Field(
        default=None, description="Briefly how this source was used (primary evidence, context, or not used)."
    )


class IssueViewSection(BaseModel):
    heading: str = Field(
        description="Lettered topic heading, e.g. 'A. Economy, inflation, and affordability'."
    )
    subtitle: str | None = Field(
        default=None,
        description="Optional short sub-heading such as 'Major recurring theme' or 'International affairs'.",
    )
    thesis: str = Field(
        description="1-2 sentence core explanation of what the politician argues on this issue."
    )
    main_arguments: list[str] = Field(
        default_factory=list,
        description="Bullet points summarizing their main arguments, policy positions, or sub-topic stances.",
    )
    policies_and_legislation: list[str] = Field(
        default_factory=list,
        description="Specific bills, policies, or proposals the politician supports or opposes on this issue.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Dated, source-typed statements demonstrating the position, each with analysis.",
    )
    dated_examples: list[str] = Field(
        default_factory=list,
        description="Specific dated speech, floor remark, interview, or statement examples with venue/source attribution.",
    )
    source_urls: list[str] = Field(default_factory=list)


class SpeechSummary(BaseModel):
    speaker: str | None = None
    title: str | None = None
    date: str | None = None
    overview: str
    issue_sections: list[IssueViewSection] = Field(
        default_factory=list,
        description="Detailed lettered (A., B., C....) breakdown of the speaker's views on current events and policy topics.",
    )
    overall_positions: list[str] = Field(
        default_factory=list,
        description="Concise summary items of consistent political priorities (e.g. 'Economic policy: Reduce government spending...').",
    )
    attribution_note: str | None = Field(
        default=None,
        description="Neutrality distinction clarifying that these are stated political/economic arguments rather than independently established causal facts.",
    )
    philosophy_synthesis: str | None = Field(
        default=None,
        description="Paragraph explaining how positions across policy areas connect to the broader political philosophy.",
    )
    evidence_gaps: list[str] = Field(
        default_factory=list,
        description="Policy categories with insufficient evidence in the retrieved sources.",
    )
    methodology: str | None = Field(default=None, description="How the information was collected and used.")
    source_log: list[SourceLogEntry] = Field(default_factory=list)
    keyword_patterns: list[str] = Field(
        default_factory=list,
        description="Patterns in recurring keywords, phrases, and framing the speaker uses for specific issues.",
    )
    current_event_views: list[str] = Field(
        default_factory=list,
        description="Highlighted viewpoints and statements on current events and active policy debates.",
    )
    main_themes: list[str] = Field(default_factory=list)
    policy_proposals: list[str] = Field(default_factory=list)
    claims_and_quotes: list[SpeechClaim] = Field(default_factory=list)
    omissions_and_caveats: list[str] = Field(default_factory=list)
    sources: list[AttributedSource] = Field(default_factory=list)


class SpeechCandidateItem(BaseModel):
    title: str
    date: str = Field(description="ISO date YYYY-MM-DD when known, else YYYY-MM, YYYY, or Unknown.")
    venue_or_event: str | None = None
    url: str = ""
    summary_snippet: str | None = None
    full_text: str | None = Field(
        default=None,
        description="Optional full transcript text when provided directly by an API (e.g. Digital Democracy).",
    )
    source_kind: str | None = Field(
        default=None,
        description="official government publication | transcript or recording | interview | news report | opinion article",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_nullable_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = dict(data)
            if cleaned.get("url") is None:
                cleaned["url"] = ""
            if not cleaned.get("date"):
                cleaned["date"] = "Unknown"
            return cleaned
        return data


class SpeechListResult(BaseModel):
    speaker: str
    speeches: list[SpeechCandidateItem] = Field(default_factory=list)
    notes: str | None = None
    sources: list[AttributedSource] = Field(default_factory=list)


class StateCandidateItem(BaseModel):
    name: str
    party: str | None = None
    office: str
    url: str | None = None
    source: str = "Web Search"


class StateCandidateList(BaseModel):
    state: str
    candidates: list[StateCandidateItem] = Field(default_factory=list)


class BroadSpeechSummary(BaseModel):
    speaker: str
    overview: str
    speeches_covered: list[SpeechCandidateItem] = Field(default_factory=list)
    issue_sections: list[IssueViewSection] = Field(
        default_factory=list,
        description="Detailed lettered (A., B., C....) breakdown of the politician's views on current events and policy areas across speeches.",
    )
    overall_positions: list[str] = Field(
        default_factory=list,
        description="Concise summary items of consistent political priorities across speeches (e.g. 'Economic policy: Reduce government spending...').",
    )
    attribution_note: str | None = Field(
        default=None,
        description="Neutrality distinction clarifying that these are stated political/economic arguments rather than independently established causal facts.",
    )
    philosophy_synthesis: str | None = Field(
        default=None,
        description="Paragraph explaining how positions across policy areas connect to the broader political philosophy.",
    )
    evidence_gaps: list[str] = Field(
        default_factory=list,
        description="Policy categories with insufficient evidence in the retrieved sources.",
    )
    methodology: str | None = Field(default=None, description="How the information was collected and used.")
    source_log: list[SourceLogEntry] = Field(default_factory=list)
    keyword_patterns: list[str] = Field(
        default_factory=list,
        description="Patterns in recurring keywords, phrases, and framing the politician uses across speeches for specific issues.",
    )
    current_event_views: list[str] = Field(
        default_factory=list,
        description="Highlighted viewpoints and stances on current events and active public debates across the speeches.",
    )
    main_themes: list[str] = Field(default_factory=list)
    policy_proposals: list[str] = Field(default_factory=list)
    evolution_or_consistency: list[str] = Field(default_factory=list)
    claims_and_quotes: list[SpeechClaim] = Field(default_factory=list)
    omissions_and_caveats: list[str] = Field(default_factory=list)
    sources: list[AttributedSource] = Field(default_factory=list)


class PoliticianPosition(BaseModel):
    politician: str
    position: str = Field(description="Concise, source-attributed summary of this politician's position.")
    source_urls: list[str] = Field(default_factory=list)


class IssuePositionRow(BaseModel):
    issue: str
    positions: list[PoliticianPosition] = Field(default_factory=list)
    key_differences: str
    evidence_gaps: str | None = None


class ComparisonSynthesis(BaseModel):
    overview: str
    shared_positions: list[str] = Field(default_factory=list)
    issue_comparisons: list[IssuePositionRow] = Field(default_factory=list)
    record_contrasts: list[str] = Field(default_factory=list)
    methodology_note: str
