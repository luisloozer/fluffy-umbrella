from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

if __package__:
    from .schemas import (
        BallotQuery,
        BroadSpeechSummaryRequest,
        CivicAssistantRequest,
        ComparisonRequest,
        CurrentEventViewsQuery,
        FederalBillQuery,
        FederalRegisterQuery,
        GovInfoQuery,
        ResearchQuery,
        SpeechSearchRequest,
        SpeechSummarizeRequest,
        StateBillsQuery,
        TranslationRequest,
    )
    from .service import CivicService, ServiceError
else:
    from schemas import (
        BallotQuery,
        BroadSpeechSummaryRequest,
        CivicAssistantRequest,
        ComparisonRequest,
        CurrentEventViewsQuery,
        FederalBillQuery,
        FederalRegisterQuery,
        GovInfoQuery,
        ResearchQuery,
        SpeechSearchRequest,
        SpeechSummarizeRequest,
        StateBillsQuery,
        TranslationRequest,
    )
    from service import CivicService, ServiceError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = CivicService()
    await service.startup()
    app.state.civic = service
    try:
        yield
    finally:
        await service.shutdown()


app = FastAPI(title="CivicBrief 2", version="2.2.0", lifespan=lifespan)


def _service(request: Request) -> CivicService:
    return request.app.state.civic


async def _call(coro: Any) -> Any:
    try:
        return await coro
    except ServiceError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    return _service(request).health()


@app.post("/api/research")
async def research(q: ResearchQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).research_candidate(q.to_candidate_query()))


@app.post("/api/views")
async def current_event_views(q: CurrentEventViewsQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).current_event_views(q))


@app.post("/api/speech/summarize")
async def summarize_speech(q: SpeechSummarizeRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).summarize_speech(q))


@app.post("/api/speech/discover")
async def discover_speeches(q: SpeechSearchRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).find_speeches(q))


@app.post("/api/speech/broad-summary")
async def broad_speech_summary(q: BroadSpeechSummaryRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).broad_speech_summary(q))


@app.post("/api/compare")
async def compare(q: ComparisonRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).compare_politicians(q))


@app.get("/api/elections")
async def elections(request: Request) -> dict[str, Any]:
    return await _call(_service(request).list_elections())


@app.get("/api/cities/{state}")
async def cities(state: str, request: Request) -> dict[str, Any]:
    return {"state": state.upper(), "cities": await _call(_service(request).list_state_cities(state))}


@app.get("/api/candidates/{state}")
async def state_candidates(state: str, request: Request) -> dict[str, Any]:
    return await _call(_service(request).list_state_candidates(state))


@app.post("/api/ballot")
async def ballot(q: BallotQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).ballot_lookup(q))


@app.post("/api/translate")
async def translate(q: TranslationRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).translate_text(q))


@app.post("/api/ask")
async def ask_civic(q: CivicAssistantRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).ask_civic_assistant(q))


@app.post("/api/bills/federal")
async def federal_bill(q: FederalBillQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).lookup_federal_bill(q))


@app.post("/api/bills/state")
async def state_bills(q: StateBillsQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).search_state_legislation(q))


@app.post("/api/regulations")
async def regulations(q: FederalRegisterQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).search_regulations(q))


@app.post("/api/govinfo")
async def govinfo(q: GovInfoQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).list_govinfo(q))


@app.get("/api/fec/finances")
async def fec_finances(name: str, request: Request) -> dict[str, Any]:
    return await _call(_service(request).lookup_fec_finances(name))


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
