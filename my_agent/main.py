from __future__ import annotations

import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from agents import CivicAgentEngine, create_genai_client
from cache import CacheStore
from retrieval import fetch_ballot, fetch_official_records, fetch_speech_text
from schemas import (
    BallotQuery,
    CandidateQuery,
    ComparisonRequest,
    CurrentEventViewsQuery,
    ResearchQuery,
    SpeechSummarizeRequest,
    TranslationRequest,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "cache.db"
STATIC_DIR = BASE_DIR / "static"
DEFAULT_TTL = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
TRANSLATE_TTL = 24 * 3600


class AppState:
    cache: CacheStore
    http: httpx.AsyncClient
    engine: CivicAgentEngine | None
    translate_client: Any | None
    translate_lock: asyncio.Lock


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState()
    state.cache = CacheStore(DB_PATH)
    state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=5.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )
    genai_client = create_genai_client()
    max_conc = max(1, int(os.getenv("MAX_CONCURRENT_LLM", "6")))
    state.engine = CivicAgentEngine(genai_client, max_concurrency=max_conc) if genai_client else None
    state.translate_client = None
    state.translate_lock = asyncio.Lock()
    app.state.civic = state
    try:
        yield
    finally:
        await state.http.aclose()
        if state.translate_client is not None:
            close_fn = getattr(state.translate_client, "transport", None)
            if close_fn and hasattr(close_fn, "close"):
                try:
                    await close_fn.close()
                except Exception:
                    pass
        state.cache.close()


app = FastAPI(title="CivicBrief", version="2.1.0", lifespan=lifespan)


def _state(request: Request) -> AppState:
    return request.app.state.civic


async def _run_candidate_research(state: AppState, q: CandidateQuery) -> dict[str, Any]:
    key = q.model_dump_json()

    async def _compute() -> dict[str, Any]:
        official = await fetch_official_records(state.http, state.cache, q.name, q.state, q.cycle)
        result: dict[str, Any] = {
            "candidate": q.model_dump(),
            "records": official,
            "report": None,
            "notice": "Records are possible matches, not verified ballot eligibility.",
        }
        if state.engine is None:
            result["notice"] += " Gemini key not configured; showing retrieval results only."
            return result

        try:
            report = await state.engine.research_candidate(q, official)
            result["report"] = report.model_dump()
        except Exception:
            result["notice"] += " AI research failed; check model configuration and quotas."
        return result

    data, cached = await state.cache.get_or_compute(
        "research:v2",
        key,
        DEFAULT_TTL,
        _compute,
        should_cache=lambda v: bool(v.get("report")),
    )
    return {**data, "cached": cached}


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    st = _state(request)
    return {
        "status": "ok",
        "gemini_configured": st.engine is not None,
        "civic_api_configured": bool(os.getenv("CIVIC_API_KEY")),
        "translate_configured": bool(os.getenv("GOOGLE_CLOUD_PROJECT")),
        "cache": st.cache.stats(),
    }


@app.post("/api/research")
async def research(q: ResearchQuery, request: Request) -> dict[str, Any]:
    return await _run_candidate_research(_state(request), q.to_candidate_query())


@app.post("/api/views")
async def current_event_views(q: CurrentEventViewsQuery, request: Request) -> dict[str, Any]:
    st = _state(request)
    if st.engine is None:
        raise HTTPException(503, "Gemini API credentials not configured.")

    key = q.model_dump_json()

    async def _compute() -> dict[str, Any]:
        official = await fetch_official_records(
            st.http, st.cache, q.politician, q.state, q.cycle
        )
        try:
            views = await st.engine.summarize_current_event_views(q, official)
        except Exception as exc:
            raise HTTPException(502, "Failed to synthesize current-event views.") from exc
        return {
            "query": q.model_dump(),
            "records": official,
            "views": views.model_dump(),
            "notice": "Statements are attributed to retrieved sources and require independent review.",
        }

    data, cached = await st.cache.get_or_compute("views:v1", key, DEFAULT_TTL, _compute)
    return {**data, "cached": cached}


@app.post("/api/speech/summarize")
async def summarize_speech(q: SpeechSummarizeRequest, request: Request) -> dict[str, Any]:
    st = _state(request)
    if st.engine is None:
        raise HTTPException(503, "Gemini API credentials not configured.")

    speech_text = q.text
    if not speech_text and q.speech_url:
        try:
            speech_text = await fetch_speech_text(st.http, q.speech_url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Could not fetch speech URL.") from exc

    assert speech_text is not None
    content_digest = hashlib.sha256(speech_text.encode("utf-8")).hexdigest()
    cache_key = f"{content_digest}|{q.speaker or ''}|{q.title or ''}|{q.date or ''}|{q.verify_claims}"

    async def _compute() -> dict[str, Any]:
        try:
            summary = await st.engine.summarize_speech(q, speech_text)
        except Exception as exc:
            raise HTTPException(502, "Speech summarization failed.") from exc
        return {
            "summary": summary.model_dump(),
            "char_count": len(speech_text),
            "verified_claims": q.verify_claims,
        }

    data, cached = await st.cache.get_or_compute("speech:v1", cache_key, DEFAULT_TTL, _compute)
    return {**data, "cached": cached}


@app.post("/api/compare")
async def compare(q: ComparisonRequest, request: Request) -> dict[str, Any]:
    st = _state(request)
    topic_suffix = f" Focus topics: {', '.join(q.topics)}" if q.topics else ""

    queries = [
        c.model_copy(
            update={"topic": f"{c.topic}. {topic_suffix}".strip(". ") if c.topic else (topic_suffix or None)}
        )
        if topic_suffix
        else c
        for c in q.candidates
    ]

    results = await asyncio.gather(*(_run_candidate_research(st, c) for c in queries))

    comparison = None
    if st.engine is not None and all(r.get("report") for r in results):
        comp_key = q.model_dump_json()

        async def _compute_comparison() -> dict[str, Any]:
            bundles = [
                {
                    "candidate": r["candidate"],
                    "records": r["records"],
                    "report": r["report"],
                }
                for r in results
            ]
            assert st.engine is not None
            synth = await st.engine.compare_politicians(bundles, q.topics)
            return synth.model_dump()

        try:
            comparison, _ = await st.cache.get_or_compute(
                "compare:v2", comp_key, DEFAULT_TTL, _compute_comparison
            )
        except Exception:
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


@app.post("/api/ballot")
async def ballot(q: BallotQuery, request: Request) -> dict[str, Any]:
    st = _state(request)
    return await fetch_ballot(st.http, st.cache, q.address, q.election_id)


@app.post("/api/translate")
async def translate(q: TranslationRequest, request: Request) -> dict[str, Any]:
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise HTTPException(503, "Translation not configured")

    st = _state(request)
    cache_key = f"{q.language}|{q.text}"

    async def _compute() -> dict[str, Any]:
        from google.cloud import translate_v3

        async with st.translate_lock:
            if st.translate_client is None:
                st.translate_client = translate_v3.TranslationServiceAsyncClient()
            client = st.translate_client

        try:
            resp = await client.translate_text(
                request={
                    "parent": f"projects/{project}/locations/global",
                    "contents": [q.text],
                    "mime_type": "text/plain",
                    "target_language_code": q.language,
                    "source_language_code": "en",
                }
            )
            return {"text": resp.translations[0].translated_text}
        except Exception as exc:
            raise HTTPException(503, "Translation unavailable") from exc

    data, cached = await st.cache.get_or_compute("translate:v1", cache_key, TRANSLATE_TTL, _compute)
    return {**data, "cached": cached}


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
