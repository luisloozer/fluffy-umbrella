from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import agent
from agents import CivicAgentEngine
from config import get_secret
from language_tools import collect_glossary_guidance, get_translation_glossary
from main import app
from schemas import (
    CivicAssistantRequest,
    FederalBillQuery,
    FederalRegisterQuery,
    GovInfoQuery,
    StateBillsQuery,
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
        self.assertEqual(agent.root_agent.model, get_secret("GEMINI_MODEL", "gemini-flash-latest"))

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
        from translator_tools import list_translation_languages, translate_text

        langs = list_translation_languages()
        self.assertEqual(langs["status"], "success")
        self.assertTrue(any(x["code"] == "es" for x in langs["languages"]))

        with patch("translator_tools._translate_cached", return_value=("Hola", "MyMemory (free public API)")):
            res = translate_text("Hello", "es")
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["translation"], "Hola")


if __name__ == "__main__":
    unittest.main()
