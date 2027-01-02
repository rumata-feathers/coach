"""Conversation and admin API routes.

Endpoints:
  POST /users            — create a user, return their UUID
  POST /chat             — process one turn, return the assistant response
  POST /admin/distill/{user_id} — trigger the distillation job for a user
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from career_coach.api.limiter import limiter
from career_coach.atlas.compare import (
    Marks,
    Results,
    Round,
    Score,
    comparable,
    draw,
    results,
    save,
)
from career_coach.atlas.models import Liking
from career_coach.atlas.people import Person, open_copy, people
from career_coach.atlas.pipeline import AtlasPipeline
from career_coach.atlas.repo import AtlasRepo
from career_coach.config import get_settings
from career_coach.db import get_pool, is_local_dsn
from career_coach.intake.extract import MAX_BYTES, UnreadableFileError, text_from
from career_coach.llm.factory import LLMFactory
from career_coach.pipeline.mentor import MentorPipeline
from career_coach.pipeline.progress import ProgressEvent, ProgressSink
from career_coach.pipeline.turn import TurnPipeline, TurnResult

logger = logging.getLogger("career_coach.api.routes")


# ---- Admin gate ----------------------------------------------------------


async def _require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Dependency: validate X-Admin-Token against ADMIN_TOKEN env var.

    Without ADMIN_TOKEN the endpoint works only against a local database, so a
    deployment that forgot the variable is closed rather than open.
    """
    settings = get_settings()
    expected = settings.admin_token
    if expected is None:
        if is_local_dsn(settings.supabase_db_url):
            return
        raise HTTPException(status_code=403, detail="ADMIN_TOKEN is not configured")
    if x_admin_token != expected:
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Token")


# ---- Shared factory (one per process) ------------------------------------

_factory: LLMFactory | None = None


def _get_factory() -> LLMFactory:
    global _factory
    if _factory is None:
        _factory = LLMFactory()
    return _factory


# ---- Request / Response schemas -----------------------------------------


class CreateUserRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=200)
    is_test: bool = Field(
        default=False,
        description="Mark as a test/dev user; excluded from daily reports by default.",
    )


class CreateUserResponse(BaseModel):
    user_id: UUID


class ChatRequest(BaseModel):
    user_id: UUID
    message: str = Field(..., min_length=1)
    session_id: UUID | None = None
    mentor: bool = Field(default=False, description="Talk to the mentor (docs/mentor.md).")
    atlas: bool = Field(default=False, description="Talk beside the map (docs/atlas.md).")
    about: str = Field(default="", max_length=200, description="Key of the blob selected.")


class BranchRequest(BaseModel):
    """Grow open blobs from one blob."""

    user_id: UUID
    key: str = Field(..., max_length=200)
    reach: float = Field(default=0.5, ge=0, le=1, description="0 close, 1 wide.")
    me: bool = Field(default=False, description="On the map of the person.")


class AnswerRequest(BaseModel):
    """Yes or no to something on the map of the person."""

    user_id: UUID
    key: str = Field(..., max_length=200)
    yes: bool


class LikeRequest(BaseModel):
    """More or less like this branch; null takes it back."""

    user_id: UUID
    key: str = Field(..., max_length=200)
    liking: Liking | None = None


class ChatResponse(BaseModel):
    response: str
    turn_id: UUID | None
    session_id: UUID
    clarification_only: bool = False
    chart_specs: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    options: list[dict[str, Any]] = Field(
        default_factory=list, description="Tappable next steps: name and one line each."
    )
    path: list[str] = Field(
        default_factory=list, description="Where this reply sits on the career tree."
    )
    more: bool = Field(default=False, description="The student can ask for different options.")
    portrait: dict[str, Any] = Field(
        default_factory=dict,
        description="What is understood about the person: the mentor's portrait or the map.",
    )


class DistillRequest(BaseModel):
    """Optional run parameters for the distillation job."""

    dry_run: bool = False


class DistillResponse(BaseModel):
    status: str
    user_id: UUID
    message: str


# ---- Router --------------------------------------------------------------

router = APIRouter()

_KEEPALIVE_S = 5.0
_READ_LIMIT_S = 15.0


@router.post("/users", response_model=CreateUserResponse, status_code=201, tags=["users"])
@limiter.limit("5/hour")
async def create_user(request: Request, body: CreateUserRequest) -> CreateUserResponse:
    """Create a new user and return their UUID."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        user_id = await conn.fetchval(
            "INSERT INTO users (display_name, is_test) VALUES ($1, $2) RETURNING user_id",
            body.display_name,
            body.is_test,
        )
    logger.info("Created user %s ('%s', is_test=%s).", user_id, body.display_name, body.is_test)
    return CreateUserResponse(user_id=user_id)


@router.post("/chat", tags=["conversation"])
@limiter.limit("60/hour")
async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
    """Process one user turn and stream the assistant response as SSE.

    Uses Server-Sent Events so Railway's 30-second idle timeout does not
    disconnect long-running Flow C pipeline calls.  The stream emits:
      • ``event: progress`` messages as each pipeline step starts
        (``{"step", "label", "detail"}``)
      • ``": keepalive"`` comment lines after 5 s without other output
      • A final ``data: {…JSON…}`` line with the full ChatResponse payload

    Clients that do not speak SSE can read the raw body: the final line is
    always a valid ``data:`` event they can parse directly.

    Errors are emitted as ``data: {"error": "…", …}`` so the client gets a
    structured payload even on failure (never a naked 500 that the frontend
    cannot display).
    """
    # Verify user exists — do this before entering the SSE stream so a 404
    # can still be returned as a proper HTTP error (not an SSE error event).
    pool = await get_pool()
    async with pool.acquire() as conn:
        exists = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM users WHERE user_id = $1)", body.user_id
        )
    if not exists:
        raise HTTPException(status_code=404, detail=f"User {body.user_id} not found.")

    factory = _get_factory()
    pipeline: TurnPipeline | MentorPipeline = TurnPipeline(factory)
    if body.atlas:
        pipeline = AtlasPipeline(factory)
    elif body.mentor:
        pipeline = MentorPipeline(factory)

    def _run(sink: ProgressSink) -> Awaitable[TurnResult]:
        if isinstance(pipeline, AtlasPipeline):
            return pipeline.process_turn(
                body.user_id, body.message, body.session_id, sink, about=body.about
            )
        return pipeline.process_turn(
            user_id=body.user_id,
            user_message=body.message,
            session_id=body.session_id,
            on_progress=sink,
        )

    return StreamingResponse(
        turn_event_stream(
            _run,
            user_id=body.user_id,
            # The map's finds are offered to the shared graph while the request is still alive.
            after=pipeline.drain_background
            if body.atlas or get_settings().drain_background_tasks
            else None,
        ),
        media_type="text/event-stream",
        headers={
            # Instruct proxies not to buffer the stream.
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/added", tags=["conversation"])
@limiter.limit("10/hour")
async def add_context(
    request: Request, user_id: UUID, session_id: UUID | None = None, atlas: bool = False
) -> StreamingResponse:
    """Read a CV, LinkedIn export or pasted text sent as the raw body, and reply to it.

    The body is never stored: the mentor keeps short notes. The reply streams like
    ``/chat``. What cannot be read is a 422 whose detail is the reason:
    too_big, locked, no_text, unsupported, not_about_you; 503 when reading failed.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        exists = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM users WHERE user_id = $1)", user_id
        )
    if not exists:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(status_code=422, detail="too_big")
    try:
        text = await asyncio.wait_for(asyncio.to_thread(text_from, bytes(body)), _READ_LIMIT_S)
    except UnreadableFileError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=422, detail="no_text") from exc
    factory = _get_factory()
    pipeline = AtlasPipeline(factory) if atlas else MentorPipeline(factory)
    added = await pipeline.read_added(text, user_id)
    if added is None:
        raise HTTPException(status_code=503, detail="try_again")
    if not added.notes:
        raise HTTPException(status_code=422, detail="not_about_you")

    def _run(sink: ProgressSink) -> Awaitable[TurnResult]:
        return pipeline.process_added(user_id, added, text, session_id, on_progress=sink)

    return StreamingResponse(
        turn_event_stream(_run, user_id=user_id, after=pipeline.drain_background),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/atlas", tags=["conversation"])
async def saved_atlas(user_id: UUID) -> dict[str, Any]:
    """The person's map and latest chat, so that both are there when they come back."""
    repo = AtlasRepo()
    saved = await repo.load(user_id)
    turns = await repo.chat(saved.session_id) if saved.session_id else []
    return {"map": saved.map.model_dump(), "session_id": saved.session_id, "turns": turns}


@router.post("/atlas/branch", tags=["conversation"])
@limiter.limit("120/hour")
async def branch_out(request: Request, body: BranchRequest) -> dict[str, Any]:
    """Grow open blobs from the one they double-clicked, and return the map."""
    drawn = await AtlasPipeline(_get_factory()).branch(
        body.user_id, body.key, body.reach, me=body.me
    )
    return {"map": drawn.model_dump()}


@router.post("/atlas/like", tags=["conversation"])
@limiter.limit("600/hour")
async def like(request: Request, body: LikeRequest) -> dict[str, Any]:
    """Keep whether they want more or less like a branch, and return the map."""
    drawn = await AtlasRepo().change(body.user_id, lambda m: m.liked(body.key, body.liking))
    return {"map": drawn.model_dump()}


@router.post("/atlas/answer", tags=["conversation"])
@limiter.limit("600/hour")
async def answer(request: Request, body: AnswerRequest) -> dict[str, Any]:
    """Keep a yes or no to something on the map of the person, and return the map."""
    drawn = await AtlasPipeline(_get_factory()).answer(body.user_id, body.key, body.yes)
    return {"map": drawn.model_dump()}


@router.get("/people", tags=["testing"])
async def test_people() -> list[Person]:
    """The invented people of the page at ``/try/``."""
    return list(people().values())


@router.post("/people/{person_id}", status_code=201, tags=["testing"])
@limiter.limit("60/hour")
async def open_person(request: Request, person_id: str) -> CreateUserResponse:
    """A fresh copy of an invented person's chat and map, as a new test user."""
    if person_id not in people():
        raise HTTPException(status_code=404, detail=f"Nobody called {person_id}.")
    return CreateUserResponse(user_id=await open_copy(person_id))


@router.get("/comparisons", tags=["testing"])
async def who_to_compare() -> dict[str, str]:
    """Names of the people at least two versions have talked to, by id."""
    return {p.id: p.name for p in people().values() if len(comparable(p.id)) > 1}


@router.get("/comparisons/results", tags=["testing"])
async def comparison_results() -> Results:
    """Which version people preferred, and how each did against the hidden answers."""
    return await results()


@router.get("/comparisons/{person_id}", tags=["testing"])
async def comparison(person_id: str) -> Round:
    """Two versions' suggestions for one person, mixed."""
    if person_id not in people() or len(comparable(person_id)) < 2:
        raise HTTPException(status_code=404, detail="Nothing to compare.")
    return draw(person_id, random.Random())


@router.post("/comparisons", status_code=201, tags=["testing"])
@limiter.limit("60/hour")
async def compared(request: Request, body: Marks) -> list[Score]:
    """Keep someone's marks, and say how each version did."""
    known = comparable(body.person) if body.person in people() else []
    if len(set(body.sides)) < 2 or not set(body.sides) <= set(known):
        raise HTTPException(status_code=404, detail="Nothing to compare.")
    return await save(body)


async def turn_event_stream(
    run: Callable[[ProgressSink], Awaitable[TurnResult]],
    *,
    user_id: UUID,
    keepalive_s: float = _KEEPALIVE_S,
    after: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    """Run one turn and yield its SSE messages (progress, keepalives, result).

    Progress events are forwarded as they happen. The last message is always
    a bare ``data:`` line: the ChatResponse, or an error payload. When
    ``after`` is given, it is awaited once the result has been sent and before
    the stream closes, so the host keeps the request alive while it runs.
    """
    queue: asyncio.Queue[ProgressEvent] = asyncio.Queue()
    task = asyncio.ensure_future(run(queue.put_nowait))
    try:
        while not task.done():
            getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait(
                {task, getter}, timeout=keepalive_s, return_when=asyncio.FIRST_COMPLETED
            )
            if getter in done:
                yield f"event: progress\ndata: {getter.result().model_dump_json()}\n\n"
                continue
            getter.cancel()
            if not done:
                yield ": keepalive\n\n"
        while not queue.empty():
            yield f"event: progress\ndata: {queue.get_nowait().model_dump_json()}\n\n"
        result = await task
    except Exception as exc:
        logger.exception("Pipeline error for user %s: %s", user_id, exc)
        payload = json.dumps({"error": "pipeline_error", "message": str(exc)})
        yield f"data: {payload}\n\n"
        return

    resp = ChatResponse(
        response=result.response,
        turn_id=result.turn_id,
        session_id=result.session_id,
        clarification_only=result.clarification_only,
        chart_specs=result.chart_specs,
        citations=result.citations,
        options=result.options,
        path=result.path,
        more=result.more,
        portrait=result.portrait,
    )
    yield f"data: {resp.model_dump_json()}\n\n"
    if after is not None:
        try:
            await after()
        except Exception:
            logger.exception("Post-response work failed for user %s", user_id)


@router.post(
    "/admin/distill/{user_id}",
    response_model=DistillResponse,
    tags=["admin"],
    dependencies=[Depends(_require_admin)],
)
async def distill(
    user_id: UUID,
    body: DistillRequest,
    background_tasks: BackgroundTasks,
) -> DistillResponse:
    """Trigger the distillation job for a specific user.

    In v0 this is a stub — the actual distillation logic lives in
    :mod:`career_coach.jobs.distillation` (Task 10). The endpoint exists so
    the HTTP interface is stable while the job is being developed.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        exists = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM users WHERE user_id = $1)", user_id
        )
    if not exists:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

    if not body.dry_run:
        background_tasks.add_task(_run_distillation, user_id)

    return DistillResponse(
        status="queued" if not body.dry_run else "dry_run",
        user_id=user_id,
        message=(
            "Distillation job queued in background."
            if not body.dry_run
            else "Dry run — no job scheduled."
        ),
    )


async def _run_distillation(user_id: UUID) -> None:
    """Background wrapper for the distillation job (Task 10 implementation)."""
    try:
        from career_coach.jobs.distillation import (
            run_distillation,
        )

        await run_distillation(user_id)
    except ImportError:
        logger.warning(
            "Distillation job not yet implemented (Task 10). Skipping distillation for user %s.",
            user_id,
        )
    except Exception as exc:
        logger.exception("Distillation failed for user %s: %s", user_id, exc)
