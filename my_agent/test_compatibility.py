from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import agent
from agents import CivicAgentEngine, sort_speeches_newest_first
from config import get_secret
from language_tools import collect_glossary_guidance, get_translation_glossary
from main import app
from schemas import (
    BroadSpeechSummary,
    BroadSpeechSummaryRequest,
    CivicAssistantRequest,
    FederalBillQuery,
    FederalRegisterQuery,
    GovInfoQuery,
    SpeechCandidateItem,
    SpeechListResult,
    SpeechSearchRequest,
    SpeechSummary,
    StateBillsQuery,
    StateCandidateItem,
    StateCandidateList,
    TranslationBatch,
)
from service import CivicService


class _FakeModels:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeGenAIClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.vertexai = False
        self.aio = SimpleNamespace(models=_FakeModels(responses))


class MergedCompatibilityTests(unittest.TestCase):
    def test_adk_root_agent_uses_unified_model_and_15_tools(self) -> None:
        self.assertIsNotNone(agent.root_agent)
        self.assertEqual(len(agent.CIVIC_TOOLS), 15)
        self.assertEqual(agent.root_agent.model, get_secret("GEMINI_MODEL", "gemini-3.8-flash"))

    def test_glossary_guidance_detects_contested_and_bill_terms(self) -> None:
        res = get_translation_glossary("This bill addresses estate tax and gerrymandering.", "es")
        terms = {e["english_term"] for e in res["entries"]}
        self.assertIn("bill (proposed law)", terms)
        self.assertIn("estate tax", terms)
        self.assertIn("gerrymandering", terms)

        batch_entries = collect_glossary_guidance(["The bill proposes an amendment."], "es")
        self.assertTrue(any(e["english_term"] == "bill (proposed law)" for e in batch_entries))

    def test_config_aliases_work_for_govinfo_and_user_keys(self) -> None:
        with patch.dict(os.environ, {"govinfo_key": "demo_gov_key"}, clear=False):
            os.environ.pop("GOVINFO_API_KEY", None)
            self.assertEqual(get_secret("GOVINFO_API_KEY"), "demo_gov_key")

    def test_fastapi_health_and_new_routes(self) -> None:
        with TestClient(app) as client:
            health_resp = client.get("/api/health")
            self.assertEqual(health_resp.status_code, 200)
            body = health_resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertIn("govinfo_configured", body)
            self.assertIn("free_translator_configured", body)
            self.assertIn("model", body)

            # Without GOOGLE_API_KEY, /api/ask returns 503 cleanly.
            with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
                pass  # Client already started up; verify route validation works.
            bad_bill = client.post("/api/bills/federal", json={"congress": 10, "bill_type": "hr", "number": 1})
            self.assertEqual(bad_bill.status_code, 422)

    def test_engine_tool_loop_executes_adapted_tool(self) -> None:
        import asyncio

        tool_call_part = SimpleNamespace(
            function_call=SimpleNamespace(
                name="get_translation_glossary",
                args={"text": "This bill covers an amendment.", "target_language": "es"},
            )
        )
        step1 = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[tool_call_part]))],
            text="",
        )
        step2 = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(function_call=None)]))],
            text="Neutral explanation ready.",
        )
        fake_client = _FakeGenAIClient([step1, step2])
        engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]

        result = asyncio.run(engine.ask_civic_question("Explain a bill in Spanish"))
        self.assertEqual(result["answer"], "Neutral explanation ready.")
        self.assertEqual(result["tools_used"], ["get_translation_glossary"])
        self.assertTrue(result["glossary_applied"])

    def test_translate_batch_injects_glossary_guidance(self) -> None:
        import asyncio

        synth_resp = SimpleNamespace(parsed=TranslationBatch(translations=["El proyecto de ley."]))
        fake_client = _FakeGenAIClient([synth_resp])
        engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]

        out = asyncio.run(engine.translate_batch(["The bill."], "es"))
        self.assertEqual(out, ["El proyecto de ley."])
        prompt_sent = fake_client.aio.models.calls[0]["contents"]
        self.assertIn("proyecto de ley", prompt_sent)

    def test_service_direct_tool_wrappers_handle_missing_keys_gracefully(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                try:
                    with patch.dict(os.environ, {"CONGRESS_API_KEY": ""}, clear=False):
                        return await svc.lookup_federal_bill(
                            FederalBillQuery(congress=119, bill_type="hr", number=1)
                        )
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertEqual(res["info"]["status"], "error")
            self.assertIn("CONGRESS_API_KEY", res["info"]["message"])

    def test_free_translator_tools_and_fallback(self) -> None:
        from translater_tools import list_translation_languages, translate_text

        langs = list_translation_languages()
        self.assertEqual(langs["status"], "success")
        self.assertTrue(any(x["code"] == "es" for x in langs["languages"]))

        with patch("translater_tools._translate_cached", return_value=("Hola", "MyMemory (free public API)")):
            res = translate_text("Hello", "es")
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["translation"], "Hola")

    def test_speech_sorting_most_recent_to_oldest(self) -> None:
        items = [
            SpeechCandidateItem(title="Old Speech", date="2023-04-10", url="https://example.com/1"),
            SpeechCandidateItem(title="Unknown Date", date="Unknown", url="https://example.com/0"),
            SpeechCandidateItem(title="Newest Speech", date="2026-11-02", url="https://example.com/3"),
            SpeechCandidateItem(title="Mid Speech", date="2025-07", url="https://example.com/2"),
        ]
        ordered = sort_speeches_newest_first(items)
        self.assertEqual(
            [x.title for x in ordered],
            ["Newest Speech", "Mid Speech", "Old Speech", "Unknown Date"],
        )

    def test_discover_speeches_and_broad_summary(self) -> None:
        import asyncio

        unsorted = SpeechListResult(
            speaker="Jane Doe",
            speeches=[
                SpeechCandidateItem(title="Spring Remarks", date="2025-03-01", url="https://example.com/s1"),
                SpeechCandidateItem(title="Fall Keynote", date="2026-09-15", url="https://example.com/s2"),
            ],
        )
        broad = BroadSpeechSummary(
            speaker="Jane Doe",
            overview="Consistent focus on infrastructure and workforce training.",
            speeches_covered=unsorted.speeches,
            main_themes=["Infrastructure", "Workforce"],
        )
        responses = [
            SimpleNamespace(text="notes1", candidates=[]),
            SimpleNamespace(parsed=unsorted),
            SimpleNamespace(text="notes2", candidates=[]),
            SimpleNamespace(parsed=broad),
        ]
        fake_client = _FakeGenAIClient(responses)
        engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]

        found = asyncio.run(engine.discover_speeches("Jane Doe", state="CA"))
        self.assertEqual([s.title for s in found.speeches], ["Fall Keynote", "Spring Remarks"])

        summary = asyncio.run(engine.summarize_all_speeches("Jane Doe", found.speeches))
        self.assertEqual([s.title for s in summary.speeches_covered], ["Fall Keynote", "Spring Remarks"])
        self.assertIn("infrastructure", summary.overview.lower())

    def test_service_speech_search_fallback_when_scrape_blocked(self) -> None:
        import asyncio

        fallback_summary = SpeechSummary(
            speaker="Jane Doe",
            title="Fall Keynote",
            date="2026-09-15",
            overview="Grounded search fallback summary.",
        )
        fake_client = _FakeGenAIClient([
            SimpleNamespace(text="notes", candidates=[]),
            SimpleNamespace(parsed=fallback_summary),
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                svc.engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]
                try:
                    with patch("service.fetch_speech_text", side_effect=ValueError("Blocked")):
                        from schemas import SpeechSummarizeRequest

                        return await svc.summarize_speech(
                            SpeechSummarizeRequest(
                                speech_url="https://example.com/blocked",
                                speaker="Jane Doe",
                                title="Fall Keynote",
                                date="2026-09-15",
                                allow_search_fallback=True,
                            )
                        )
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertTrue(res.get("fallback_used"))
            self.assertEqual(res["summary"]["overview"], "Grounded search fallback summary.")

    def test_state_candidates_listing_and_fallback(self) -> None:
        import asyncio

        fallback_cands = StateCandidateList(
            state="VT",
            candidates=[
                StateCandidateItem(name="Bernie Sanders", party="Independent", office="U.S. Senator (VT)"),
                StateCandidateItem(name="Peter Welch", party="Democratic", office="U.S. Senator (VT)"),
            ],
        )
        fake_client = _FakeGenAIClient([
            SimpleNamespace(text="notes", candidates=[]),
            SimpleNamespace(parsed=fallback_cands),
        ])

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                svc.engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]
                try:
                    with patch(
                        "service.fetch_state_candidates",
                        return_value={"state": "VT", "state_name": "Vermont", "candidates": [], "sources_used": []},
                    ):
                        return await svc.list_state_candidates("vt")
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertEqual(res["state"], "VT")
            self.assertEqual([c["name"] for c in res["candidates"]], ["Bernie Sanders", "Peter Welch"])
            self.assertTrue(all("research_query" in c for c in res["candidates"]))

    def test_speech_schema_normalization_and_fenced_json_parse(self) -> None:
        import asyncio

        item = SpeechCandidateItem(title="Town Hall", date="", url=None)  # type: ignore[arg-type]
        self.assertEqual(item.url, "")
        self.assertEqual(item.date, "Unknown")

        req = SpeechSearchRequest(speaker="  JANE DOE  ", state="ca", office="X" * 120)
        self.assertEqual(req.state, "CA")
        self.assertEqual(len(req.office or ""), 100)

        fenced_json = (
            '```json\n'
            '{"speaker": "Jane Doe", "speeches": ['
            '{"title": "Floor Remarks", "date": "2026-04-01", "url": "https://example.com/r"}'
            ']}\n```'
        )
        fake_client = _FakeGenAIClient([
            SimpleNamespace(text="notes", candidates=[]),
            SimpleNamespace(text=fenced_json, parsed=None),
        ])
        engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]
        found = asyncio.run(engine.discover_speeches("JANE DOE", state="CA"))
        self.assertEqual(len(found.speeches), 1)
        self.assertEqual(found.speeches[0].title, "Floor Remarks")

    def test_find_speeches_merges_apis_and_falls_back_when_ai_fails(self) -> None:
        import asyncio
        from service import ServiceError

        api_payload = {
            "speeches": [
                {
                    "title": "Congressional Floor Statement",
                    "date": "2026-08-12",
                    "venue_or_event": "Congressional Record (GovInfo)",
                    "url": "https://www.govinfo.gov/content/pkg/CREC-2026-08-12/html/CREC-2026-08-12-pt1-PgS1.htm",
                    "summary_snippet": "Official record.",
                }
            ],
            "sources_used": ["GovInfo"],
            "errors": [],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run_fallback() -> dict:
                await svc.startup()
                svc.engine = CivicAgentEngine(_FakeGenAIClient([]))  # type: ignore[arg-type]
                try:
                    with (
                        patch("service.fetch_official_speeches", return_value=api_payload),
                        patch.object(svc.engine, "discover_speeches", side_effect=RuntimeError("HTTP 429 quota")),
                    ):
                        return await svc.find_speeches(SpeechSearchRequest(speaker="Jane Doe", state="CA"))
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run_fallback())
            self.assertEqual(len(res["speeches"]), 1)
            self.assertEqual(res["speeches"][0]["title"], "Congressional Floor Statement")
            self.assertIn("GovInfo", res.get("notes") or "")

            async def _run_both_fail() -> None:
                await svc.startup()
                svc.engine = CivicAgentEngine(_FakeGenAIClient([]))  # type: ignore[arg-type]
                try:
                    with (
                        patch(
                            "service.fetch_official_speeches",
                            return_value={"speeches": [], "sources_used": [], "errors": []},
                        ),
                        patch.object(svc.engine, "discover_speeches", side_effect=TimeoutError("timed out")),
                    ):
                        await svc.find_speeches(SpeechSearchRequest(speaker="Nobody"))
                finally:
                    await svc.shutdown()

            with self.assertRaises(ServiceError) as ctx:
                asyncio.run(_run_both_fail())
            self.assertIn("timed out", ctx.exception.detail)

    def test_filter_candidates_with_speeches_hides_missing_and_flags_insufficient(self) -> None:
        import asyncio

        candidates = [
            {
                "name": "Senator Alpha",
                "office": "U.S. Senator (CA)",
                "source": "Congress.gov",
                "research_query": {"name": "Senator Alpha", "state": "CA", "cycle": 2026, "office": "U.S. Senator"},
            },
            {
                "name": "Local Candidate Beta",
                "office": "State Assembly",
                "source": "Open States",
                "research_query": {"name": "Local Candidate Beta", "state": "CA", "cycle": 2026, "office": "State Assembly"},
            },
        ]

        async def _fake_fetch(_http, _cache, speaker: str, **_kwargs):
            if speaker == "Senator Alpha":
                return {
                    "speeches": [{"title": "Floor Remarks", "date": "2026-06-01", "url": "https://example.com/1"}],
                    "sources_used": ["GovInfo"],
                    "errors": [],
                }
            return {"speeches": [], "sources_used": [], "errors": []}

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                try:
                    with patch("service.fetch_official_speeches", side_effect=_fake_fetch):
                        return await svc.filter_candidates_with_speeches(candidates)
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertEqual([c["name"] for c in res["candidates"]], ["Senator Alpha"])
            self.assertEqual(res["hidden_count"], 1)
            self.assertTrue(res["insufficient_data"])
            self.assertEqual(res["candidates"][0]["speech_count"], 1)

    def test_congress_candidates_kept_with_google_search_and_current_event_views(self) -> None:
        import asyncio

        broad = BroadSpeechSummary(
            speaker="Rep. Gamma",
            overview="Focus on energy and housing.",
            current_event_views=["Supports grid modernization (2026-05-01)."],
        )
        self.assertEqual(broad.current_event_views, ["Supports grid modernization (2026-05-01)."])

        candidates = [
            {
                "name": "Rep. Gamma",
                "office": "U.S. Representative (CA-12)",
                "source": "Congress.gov",
                "research_query": {"name": "Rep. Gamma", "state": "CA", "cycle": 2026, "office": "U.S. Representative"},
            },
            {
                "name": "Local Candidate Beta",
                "office": "State Assembly",
                "source": "Open States",
                "research_query": {"name": "Local Candidate Beta", "state": "CA", "cycle": 2026, "office": "State Assembly"},
            },
        ]

        async def _empty_fetch(_http, _cache, _speaker: str, **_kwargs):
            return {"speeches": [], "sources_used": [], "errors": []}

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                svc.engine = CivicAgentEngine(_FakeGenAIClient([]))  # type: ignore[arg-type]
                try:
                    with patch("service.fetch_official_speeches", side_effect=_empty_fetch):
                        return await svc.filter_candidates_with_speeches(candidates)
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertEqual([c["name"] for c in res["candidates"]], ["Rep. Gamma"])
            self.assertIn("Google Search (Transcripts)", res["candidates"][0]["speech_sources"])

    def test_model_404_automatically_falls_back_to_gemini_38_flash(self) -> None:
        import asyncio

        class _NotFoundError(Exception):
            status_code = 404

        class _FallbackModels:
            def __init__(self) -> None:
                self.models_tried: list[str] = []

            async def generate_content(self, **kwargs):
                model = kwargs["model"]
                self.models_tried.append(model)
                if model == "gemini-flash-latest":
                    raise _NotFoundError("404 NOT_FOUND: models/gemini-flash-latest is not found")
                return SimpleNamespace(
                    parsed=SpeechListResult(
                        speaker="Jane Doe",
                        speeches=[
                            SpeechCandidateItem(
                                title="Floor Speech",
                                date="2026-10-01",
                                url="https://example.com/speech",
                            )
                        ],
                    ),
                    text="notes",
                    candidates=[],
                )

        fake_models = _FallbackModels()
        fake_client = SimpleNamespace(vertexai=False, aio=SimpleNamespace(models=fake_models))
        with patch.dict(os.environ, {"GEMINI_MODEL": "gemini-flash-latest"}, clear=False):
            engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]
            res = asyncio.run(engine.discover_speeches("Jane Doe"))
            self.assertEqual(len(res.speeches), 1)
            self.assertIn("gemini-flash-latest", fake_models.models_tried)
            self.assertEqual(engine.search_model, "gemini-3.8-flash")

    def test_model_429_retries_and_direct_transcript_uses_single_call(self) -> None:
        import asyncio

        class _RateLimitError(Exception):
            status_code = 429

        class _RateLimitModels:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def generate_content(self, **kwargs):
                model = kwargs["model"]
                self.calls.append(model)
                if model == "gemini-3.8-flash":
                    raise _RateLimitError("429 RESOURCE_EXHAUSTED retry in 0.5s")
                return SimpleNamespace(
                    parsed=BroadSpeechSummary(
                        speaker="Jane Doe",
                        overview="Direct transcript synthesis.",
                        claims_and_quotes=[
                            SpeechClaim(claim="Grid costs fell 12%", kind="verifiable_fact_claim")
                        ],
                    ),
                    text="",
                    candidates=[],
                )

        fake_models = _RateLimitModels()
        fake_client = SimpleNamespace(vertexai=False, aio=SimpleNamespace(models=fake_models))
        engine = CivicAgentEngine(fake_client)  # type: ignore[arg-type]
        speeches = [SpeechCandidateItem(title="Energy Remarks", date="2026-10-10", url="https://example.com/e")]
        transcripts = [{"title": "Energy Remarks", "date": "2026-10-10", "url": "https://example.com/e", "excerpt": "A" * 800}]
        summary = asyncio.run(engine.summarize_all_speeches("Jane Doe", speeches, transcripts=transcripts))
        self.assertEqual(summary.overview, "Direct transcript synthesis.")
        self.assertEqual(summary.claims_and_quotes[0].claim, "Grid costs fell 12%")
        # Primary 3.8-flash tried twice (initial + backoff retry), then fell back to 3.5-flash in a single synth phase.
        self.assertEqual(fake_models.calls, ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash"])

    def test_503_failover_and_extractive_paragraph_fallback(self) -> None:
        import asyncio

        class _UnavailableError(Exception):
            status_code = 503

        class _TransientModels:
            def __init__(self, fail_all: bool = False) -> None:
                self.calls: list[str] = []
                self.fail_all = fail_all

            async def generate_content(self, **kwargs):
                model = kwargs["model"]
                self.calls.append(model)
                if self.fail_all or model == "gemini-3.8-flash":
                    raise _UnavailableError("503 UNAVAILABLE")
                return SimpleNamespace(
                    parsed=SpeechListResult(
                        speaker="Jane Doe",
                        speeches=[SpeechCandidateItem(title="Health Speech", date="2026-10-01", url="https://example.com/h")],
                    ),
                    text="notes",
                    candidates=[],
                )

        # 1) Engine fails over past 503 on 3.8-flash to 3.5-flash
        engine = CivicAgentEngine(SimpleNamespace(vertexai=False, aio=SimpleNamespace(models=_TransientModels())))  # type: ignore[arg-type]
        found = asyncio.run(engine.discover_speeches("Jane Doe"))
        self.assertEqual(len(found.speeches), 1)
        self.assertEqual(engine.search_model, "gemini-3.5-flash")

        # 2) Service falls back to extractive paragraph containing views when all Gemini models return 503
        transcript = (
            "We must lower prescription drug costs and protect Medicare for working families. "
            "Small businesses need affordable clean energy tax credits to create local jobs. "
            "Congress should pass bipartisan infrastructure funding without raising middle-class taxes."
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run_extractive() -> dict:
                await svc.startup()
                svc.engine = CivicAgentEngine(SimpleNamespace(vertexai=False, aio=SimpleNamespace(models=_TransientModels(fail_all=True))))  # type: ignore[arg-type]
                try:
                    with (
                        patch("service.fetch_speech_text", return_value=transcript),
                        patch.dict(os.environ, {"GROQ_API_KEY": "", "HF_TOKEN": ""}, clear=False),
                    ):
                        return await svc.broad_speech_summary(
                            BroadSpeechSummaryRequest(speaker="Jane Doe"),
                            speeches=[SpeechCandidateItem(title="Health & Jobs", date="2026-10-01", url="https://example.com/h")],
                        )
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run_extractive())
            self.assertEqual(res.get("backup_provider"), "extractive")
            self.assertIn("Jane Doe", res["summary"]["overview"])
            self.assertIn("Medicare", res["summary"]["overview"])
            self.assertTrue(res["summary"]["claims_and_quotes"])

    def test_async_loop_runner_cancel_stops_inflight_task(self) -> None:
        import asyncio
        import concurrent.futures
        import threading
        import time
        from service import AsyncLoopRunner

        runner = AsyncLoopRunner()
        started = threading.Event()
        outcome: list[str] = []

        async def _slow_task() -> str:
            started.set()
            await asyncio.sleep(10)
            return "done"

        def _worker() -> None:
            try:
                runner.run(_slow_task(), timeout=15.0, tag="speech_broad")
            except concurrent.futures.CancelledError:
                outcome.append("cancelled")

        t = threading.Thread(target=_worker)
        t.start()
        self.assertTrue(started.wait(timeout=2.0))
        time.sleep(0.05)
        stopped = runner.cancel("speech_broad")
        t.join(timeout=2.0)
        runner.close()
        self.assertEqual(stopped, 1)
        self.assertEqual(outcome, ["cancelled"])

    def test_groq_primary_summarizer_and_keyword_patterns(self) -> None:
        import asyncio
        from service import _extract_keyword_patterns

        patterns = _extract_keyword_patterns(
            "We must protect Medicare and lower prescription drug costs for working families while growing jobs and the economy."
        )
        self.assertTrue(any("Healthcare" in p for p in patterns))
        self.assertTrue(any(p.startswith("Economy") for p in patterns))

        groq_broad = BroadSpeechSummary(
            speaker="Jane Doe",
            overview="Jane Doe consistently argues for lowering healthcare costs and strengthening clean energy jobs.",
            keyword_patterns=["Healthcare — repeatedly uses 'prescription drug costs' and 'protect Medicare'"],
            current_event_views=["2026-10-01: Supports Medicare drug price negotiation."],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = CivicService(db_path=Path(tmpdir) / "test.db")

            async def _run() -> dict:
                await svc.startup()
                try:
                    with (
                        patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False),
                        patch.object(svc, "_groq_summarize_schema", return_value=groq_broad),
                    ):
                        return await svc.broad_speech_summary(
                            BroadSpeechSummaryRequest(speaker="Jane Doe"),
                            speeches=[SpeechCandidateItem(title="Healthcare Speech", date="2026-10-01", url="")],
                        )
                finally:
                    await svc.shutdown()

            res = asyncio.run(_run())
            self.assertEqual(res.get("provider"), "groq")
            self.assertTrue(res["summary"]["keyword_patterns"])

    def test_group_speeches_within_24h_and_groq_coercion(self) -> None:
        from agents import group_speeches_within_24h
        from service import _coerce_summary_payload

        speeches = [
            {"title": "Floor Speech A", "date": "2026-12-17", "url": "https://example.com/a"},
            {"title": "Press Remarks B", "date": "2026-12-16", "url": "https://example.com/b"},
            {"title": "Older Keynote C", "date": "2026-11-10", "url": "https://example.com/c"},
        ]
        groups = group_speeches_within_24h(speeches)
        self.assertEqual(len(groups), 2)
        self.assertTrue(groups[0]["is_grouped_24h"])
        self.assertEqual(len(groups[0]["speeches"]), 2)
        self.assertIn("24h", groups[0]["label"])
        self.assertEqual(len(groups[1]["speeches"]), 1)

        coerced = _coerce_summary_payload(
            {
                "speaker": "Jane Doe",
                "overview": "She argues for lower drug prices.",
                "keyword_patterns": None,
                "claims_and_quotes": [{"claim": "Costs fell 10%", "kind": "fact"}],
                "sources": [{"title": "News", "url": "https://example.com", "source_type": "article"}],
            },
            BroadSpeechSummary,
        )
        validated = BroadSpeechSummary.model_validate(coerced)
        self.assertEqual(validated.claims_and_quotes[0].kind, "verifiable_fact_claim")
        self.assertEqual(validated.sources[0].source_type, "news")

    def test_issue_sections_coercion_boilerplate_cleaning_and_extractive_sections(self) -> None:
        from retrieval import clean_transcript_text
        from service import _build_extractive_issue_sections, _coerce_summary_payload

        dirty = (
            "Jobs Volunteer About Blog Events Projects Help Donate Contact "
            "Rick Scott Remarks at CPAC CSPAN February 21, 2025 5:52am-6:04am EST 5:52 am >> "
            "We must balance the federal budget and stop reckless spending that drives inflation. "
            "Sponsor: Conservative Political Action Conference TOPIC FREQUENCY Washington 12 , Us 10 , Trump 5 ,"
        )
        cleaned = clean_transcript_text(dirty)
        self.assertNotIn("TOPIC FREQUENCY", cleaned)
        self.assertNotIn("Volunteer About Blog", cleaned)
        self.assertNotIn(">>", cleaned)
        self.assertIn("balance the federal budget", cleaned)

        coerced = _coerce_summary_payload(
            {
                "speaker": "Rick Scott",
                "overview": "He argues for fiscal restraint.",
                "issue_sections": [
                    {
                        "heading": "Economy, inflation, and affordability",
                        "thesis": "Scott argues the U.S. faces an affordability crisis.",
                        "main_arguments": "Federal spending contributes to inflation.",
                        "dated_examples": ["In a September 29, 2026 floor speech, he presented Rescuing America."],
                    }
                ],
                "overall_positions": "Economic policy: Reduce government spending.",
            },
            BroadSpeechSummary,
        )
        validated = BroadSpeechSummary.model_validate(coerced)
        self.assertTrue(validated.issue_sections[0].heading.startswith("A. "))
        self.assertEqual(validated.issue_sections[0].main_arguments, ["Federal spending contributes to inflation."])
        self.assertEqual(validated.overall_positions, ["Economic policy: Reduce government spending."])
        self.assertIn("Rick Scott", validated.attribution_note or "")

        speeches = [
            SpeechCandidateItem(
                title="Sen. Rick Scott Details Plan to Rescue America on Senate Floor",
                date="2026-09-29",
                url="https://www.rickscott.senate.gov/rescue",
                summary_snippet="Calls for balancing the budget, cutting regulations, and creating private-sector jobs.",
            )
        ]
        sections, overall = _build_extractive_issue_sections("Rick Scott", speeches, dirty)
        self.assertTrue(sections)
        self.assertTrue(overall)
        rendered = " ".join(
            [s.thesis for s in sections] + [a for s in sections for a in s.main_arguments]
        )
        self.assertNotIn("TOPIC FREQUENCY", rendered)
        self.assertNotIn("Volunteer", rendered)

    def test_briefing_evidence_only_from_fetched_sources_and_source_kinds(self) -> None:
        from retrieval import classify_source_kind
        from service import _build_extractive_issue_sections, _issue_gaps

        self.assertEqual(classify_source_kind("https://www.rickscott.senate.gov/x"), "official government publication")
        self.assertEqual(classify_source_kind("https://www.c-span.org/video/1"), "transcript or recording")
        self.assertEqual(classify_source_kind("https://x.com/a", "The Hill", "Opinion: Scott is wrong"), "opinion article")
        self.assertEqual(classify_source_kind("https://x.com/a", "Reuters", "Scott plan"), "news report")

        text = "We must cut federal spending and balance the budget to restore opportunity for young families."
        fetched_sp = SpeechCandidateItem(
            title="Floor Remarks", date="2026-11-02", url="https://a.senate.gov/r", venue_or_event="Senate Floor"
        )
        headline_only = SpeechCandidateItem(
            title="Scott spending budget fight", date="2026-11-03", url="https://news.example.com/z"
        )
        sections, _ = _build_extractive_issue_sections(
            "Rick Scott",
            [fetched_sp, headline_only],
            text,
            fetched_urls={fetched_sp.url},
            doc_texts={fetched_sp.url: text},
        )
        urls = [ev.url for s in sections for ev in s.evidence]
        self.assertIn("https://a.senate.gov/r", urls)
        self.assertNotIn("https://news.example.com/z", urls)
        self.assertTrue(_issue_gaps(sections))


if __name__ == "__main__":
    unittest.main()
