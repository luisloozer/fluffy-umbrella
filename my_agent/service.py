from __future__ import annotations

import asyncio
import hashlib
import tempfile
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx

if __package__:
    from .agents import CivicAgentEngine, create_genai_client
    from .cache import CacheStore
    from .config import get_secret, sync_streamlit_secrets
    from .congress_tools import get_bill_info, get_bill_text
    from .fec_tools import get_candidate_finances, search_candidates
    from .federal_register_tools import search_federal_register
    from .govinfo_tools import list_recent_govinfo_packages
    from .openstates_tools import find_state_legislators, search_state_bills
    from .retrieval import (
        fetch_ballot,
        fetch_civic_elections,
        fetch_official_records,
        fetch_speech_text,
        fetch_state_candidates,
        fetch_state_cities,
    )
    from .schemas import (
        BallotQuery,
        BroadSpeechSummaryRequest,
        CandidateQuery,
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
        TranslationRequest,
    )
    from .translater_tools import translate_text as free_translate_text
else:
    from agents import CivicAgentEngine, create_genai_client
    from cache import CacheStore
    from config import get_secret, sync_streamlit_secrets
    from congress_tools import get_bill_info, get_bill_text
    from fec_tools import get_candidate_finances, search_candidates
    from federal_register_tools import search_federal_register
    from govinfo_tools import list_recent_govinfo_packages
    from openstates_tools import find_state_legislators, search_state_bills
    from retrieval import (
        fetch_ballot,
        fetch_civic_elections,
        fetch_official_records,
        fetch_speech_text,
        fetch_state_candidates,
        fetch_state_cities,
    )
    from schemas import (
        BallotQuery,
        BroadSpeechSummaryRequest,
        CandidateQuery,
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
        TranslationRequest,
    )
    from translater_tools import translate_text as free_translate_text

T = TypeVar("T")

BASE_DIR = Path(__file__).resolve().parent
TRANSLATE_TTL = 24 * 3600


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
    """Shared async service orchestrating caching, retrieval, Gemini grounding, tools, and translation."""

    def __init__(self, db_path: Path | None = None) -> None:
        sync_streamlit_secrets()
        self.default_ttl = int(get_secret("CACHE_TTL_SECONDS", "3600"))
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
        return {
            "status": "ok",
            "model": get_secret("GEMINI_MODEL", "gemini-flash-latest"),
            "gemini_configured": self.engine is not None,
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
        scrape_error: ServiceError | None = None
        if not speech_text and q.speech_url:
            try:
                speech_text = await fetch_speech_text(http, q.speech_url)
            except ValueError as exc:
                scrape_error = ServiceError(400, str(exc))
            except httpx.HTTPError as exc:
                scrape_error = ServiceError(502, "Could not fetch speech URL.")
        elif not speech_text and not q.speech_url:
            scrape_error = ServiceError(400, "No speech URL provided.")

        if scrape_error is not None:
            if not q.allow_search_fallback:
                raise scrape_error
            cache_key = f"fallback|{q.speech_url or ''}|{q.speaker or ''}|{q.title or ''}|{q.date or ''}|{q.verify_claims}"

            async def _compute_fallback() -> dict[str, Any]:
                assert self.engine is not None
                try:
                    summary = await self.engine.summarize_speech_by_search(q)
                except Exception as exc:
                    raise ServiceError(502, "Speech summarization failed.") from exc
                return {
                    "summary": summary.model_dump(),
                    "char_count": 0,
                    "verified_claims": q.verify_claims,
                    "fallback_used": True,
                }

            data, cached = await self.cache.get_or_compute(
                "speech:v1", cache_key, self.default_ttl, _compute_fallback
            )
            return {**data, "cached": cached}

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

    async def find_speeches(self, q: SpeechSearchRequest) -> dict[str, Any]:
        """Discover public speeches by a politician, sorted chronologically (most recent first)."""
        if self.engine is None:
            raise ServiceError(503, "Gemini API credentials not configured.")
        cache_key = q.model_dump_json()

        async def _compute() -> dict[str, Any]:
            assert self.engine is not None
            try:
                result = await self.engine.discover_speeches(
                    q.speaker,
                    state=q.state,
                    office=q.office,
                    topic=q.topic,
                    limit=q.limit,
                )
            except Exception as exc:
                raise ServiceError(502, "Failed to discover speeches.") from exc
            return result.model_dump()

        data, cached = await self.cache.get_or_compute(
            "speech_list:v1",
            cache_key,
            self.default_ttl,
            _compute,
            should_cache=lambda v: bool(v.get("speeches")),
        )
        return {**data, "cached": cached}

    async def broad_speech_summary(
        self,
        q: BroadSpeechSummaryRequest,
        speeches: list[SpeechCandidateItem] | None = None,
    ) -> dict[str, Any]:
        """Generate a Broad Summary covering all discovered speeches for a politician."""
        if self.engine is None:
            raise ServiceError(503, "Gemini API credentials not configured.")
        http = self._require_http()

        if speeches is None:
            discovered = await self.find_speeches(
                SpeechSearchRequest(
                    speaker=q.speaker,
                    state=q.state,
                    office=q.office,
                    topic=q.topic,
                    limit=10,
                )
            )
            speeches = [SpeechCandidateItem(**s) for s in discovered.get("speeches", [])]

        if not speeches:
            raise ServiceError(404, f"No public speeches found for {q.speaker}.")

        cache_key = f"{q.model_dump_json()}|{','.join(s.url for s in speeches)}"

        async def _fetch_one(item: SpeechCandidateItem) -> dict[str, str] | None:
            if not item.url:
                return None
            try:
                txt = await fetch_speech_text(http, item.url)
                return {"title": item.title, "date": item.date, "url": item.url, "excerpt": txt[:12000]}
            except Exception:
                return None

        async def _compute() -> dict[str, Any]:
            assert self.engine is not None
            fetched = await asyncio.gather(*(_fetch_one(s) for s in speeches[:5]))
            transcripts = [f for f in fetched if f is not None]
            try:
                summary = await self.engine.summarize_all_speeches(
                    q.speaker,
                    speeches,
                    transcripts=transcripts,
                    topic=q.topic,
                    verify_claims=q.verify_claims,
                )
            except Exception as exc:
                raise ServiceError(502, "Broad speech summarization failed.") from exc
            return {
                "summary": summary.model_dump(),
                "speeches_count": len(speeches),
                "transcripts_fetched": len(transcripts),
                "verified_claims": q.verify_claims,
            }

        data, cached = await self.cache.get_or_compute(
            "speech_broad:v1", cache_key, self.default_ttl, _compute
        )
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
