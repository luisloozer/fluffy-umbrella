from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv

from agents import CivicAgentEngine, create_genai_client
from cache import CacheStore
from retrieval import fetch_ballot, fetch_official_records, fetch_speech_text
from schemas import (
    BallotQuery,
    CandidateQuery,
    ComparisonRequest,
    CurrentEventViewsQuery,
    SpeechSummarizeRequest,
    TranslationRequest,
)

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent
TRANSLATE_TTL = 24 * 3600


class ServiceError(Exception):
    """Domain error carrying an HTTP-compatible status code and user-safe message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def load_secrets_into_env() -> None:
    """Load .env locally and sync Streamlit st.secrets (if present) into os.environ."""
    load_dotenv()
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and str(value).strip() and not os.getenv(key):
                os.environ[key] = str(value).strip()
    except Exception:
        # st.secrets is unavailable outside Streamlit or when no secrets.toml exists.
        pass


def resolve_db_path() -> Path:
    custom = os.getenv("CIVIC_DB_PATH")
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
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="civic-async")
        self._thread.start()
        self._ready.wait()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, T], timeout: float = 180.0) -> T:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def close(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            self._loop.close()


class CivicService:
    """Shared async service orchestrating caching, retrieval, Gemini grounding, and translation."""

    def __init__(self, db_path: Path | None = None) -> None:
        load_secrets_into_env()
        self.default_ttl = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
        self.cache = CacheStore(db_path or resolve_db_path())
        self.http: httpx.AsyncClient | None = None
        self.engine: CivicAgentEngine | None = None
        self.translate_client: Any | None = None
        self.translate_lock: asyncio.Lock | None = None

    async def startup(self) -> None:
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        genai_client = create_genai_client()
        max_conc = max(1, int(os.getenv("MAX_CONCURRENT_LLM", "6")))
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
        if os.getenv("GOOGLE_CLOUD_PROJECT"):
            return "cloud_translate"
        if self.engine is not None:
            return "gemini"
        return None

    def health(self) -> dict[str, Any]:
        provider = self._translate_provider()
        return {
            "status": "ok",
            "gemini_configured": self.engine is not None,
            "civic_api_configured": bool(os.getenv("CIVIC_API_KEY")),
            "fec_configured": bool(os.getenv("FEC_API_KEY")),
            "congress_configured": bool(os.getenv("CONGRESS_API_KEY")),
            "openstates_configured": bool(os.getenv("OPENSTATES_API_KEY")),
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
            if self.engine is None:
                result["notice"] += " Gemini key not configured; showing retrieval results only."
                return result
            try:
                report = await self.engine.research_candidate(q, official)
                result["report"] = report.model_dump()
            except Exception:
                result["notice"] += " AI research failed; check model configuration and quotas."
            return result

        data, cached = await self.cache.get_or_compute(
            "research:v2",
            key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: bool(v.get("report")),
        )
        return {**data, "cached": cached}

    async def current_event_views(self, q: CurrentEventViewsQuery) -> dict[str, Any]:
        if self.engine is None:
            raise ServiceError(503, "Gemini API credentials not configured.")
        http = self._require_http()
        key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            official = await fetch_official_records(
                http, self.cache, q.politician, q.state, q.cycle
            )
            assert self.engine is not None
            try:
                views = await self.engine.summarize_current_event_views(q, official)
            except Exception as exc:
                raise ServiceError(502, "Failed to synthesize current-event views.") from exc
            return {
                "query": q.model_dump(),
                "records": official,
                "views": views.model_dump(),
                "notice": "Statements are attributed to retrieved sources and require independent review.",
            }

        data, cached = await self.cache.get_or_compute("views:v1", key, self.default_ttl, _compute)
        return {**data, "cached": cached}

    async def summarize_speech(self, q: SpeechSummarizeRequest) -> dict[str, Any]:
        if self.engine is None:
            raise ServiceError(503, "Gemini API credentials not configured.")
        http = self._require_http()

        speech_text = q.text
        if not speech_text and q.speech_url:
            try:
                speech_text = await fetch_speech_text(http, q.speech_url)
            except ValueError as exc:
                raise ServiceError(400, str(exc)) from exc
            except httpx.HTTPError as exc:
                raise ServiceError(502, "Could not fetch speech URL.") from exc

        assert speech_text is not None
        digest = hashlib.sha256(speech_text.encode("utf-8")).hexdigest()
        cache_key = f"{digest}|{q.speaker or ''}|{q.title or ''}|{q.date or ''}|{q.verify_claims}"

        async def _compute() -> dict[str, Any]:
            assert self.engine is not None
            try:
                summary = await self.engine.summarize_speech(q, speech_text)
            except Exception as exc:
                raise ServiceError(502, "Speech summarization failed.") from exc
            return {
                "summary": summary.model_dump(),
                "char_count": len(speech_text),
                "verified_claims": q.verify_claims,
            }

        data, cached = await self.cache.get_or_compute("speech:v1", cache_key, self.default_ttl, _compute)
        return {**data, "cached": cached}

    async def compare_politicians(self, q: ComparisonRequest) -> dict[str, Any]:
        topic_suffix = f" Focus topics: {', '.join(q.topics)}" if q.topics else ""
        queries = [
            c.model_copy(
                update={
                    "topic": f"{c.topic}. {topic_suffix}".strip(". ")
                    if c.topic
                    else (topic_suffix or None)
                }
            )
            if topic_suffix
            else c
            for c in q.candidates
        ]

        results = list(await asyncio.gather(*(self.research_candidate(c) for c in queries)))

        comparison = None
        if self.engine is not None and all(r.get("report") for r in results):
            comp_key = q.model_dump_json()

            async def _compute_comparison() -> dict[str, Any]:
                assert self.engine is not None
                bundles = [
                    {
                        "candidate": r["candidate"],
                        "records": r["records"],
                        "report": r["report"],
                    }
                    for r in results
                ]
                synth = await self.engine.compare_politicians(bundles, q.topics)
                return synth.model_dump()

            try:
                comparison, _ = await self.cache.get_or_compute(
                    "compare:v2", comp_key, self.default_ttl, _compute_comparison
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

    async def ballot_lookup(self, q: BallotQuery) -> dict[str, Any]:
        return await fetch_ballot(self._require_http(), self.cache, q.address, q.election_id)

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

    async def translate_batch(self, texts: list[str], language: str) -> dict[str, Any]:
        if not texts:
            return {"translations": [], "provider": self._translate_provider(), "cached": True}

        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project and self.engine is None:
            raise ServiceError(
                503, "Translation not configured. Set GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT."
            )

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

            if translated_missing is None:
                if self.engine is None:
                    raise ServiceError(503, "Translation unavailable")
                try:
                    # Chunk into <=40 strings per call to stay well within structured output limits.
                    translated_missing = []
                    for i in range(0, len(missing), 40):
                        chunk = missing[i : i + 40]
                        translated_missing.extend(
                            await self.engine.translate_batch(chunk, language)
                        )
                    provider = "gemini"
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
