from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from schemas import (
    BallotQuery,
    ComparisonRequest,
    CurrentEventViewsQuery,
    ResearchQuery,
    SpeechSummarizeRequest,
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


app = FastAPI(title="CivicBrief", version="2.1.0", lifespan=lifespan)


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


@app.post("/api/compare")
async def compare(q: ComparisonRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).compare_politicians(q))


@app.get("/api/elections")
async def elections(request: Request) -> dict[str, Any]:
    return await _call(_service(request).list_elections())


@app.get("/api/cities/{state}")
async def cities(state: str, request: Request) -> dict[str, Any]:
    return {"state": state.upper(), "cities": await _call(_service(request).list_state_cities(state))}


@app.post("/api/ballot")
async def ballot(q: BallotQuery, request: Request) -> dict[str, Any]:
    return await _call(_service(request).ballot_lookup(q))


@app.post("/api/translate")
async def translate(q: TranslationRequest, request: Request) -> dict[str, Any]:
    return await _call(_service(request).translate_text(q))


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
