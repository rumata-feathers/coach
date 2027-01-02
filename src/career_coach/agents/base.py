"""Agent base class and utilities.

Every agent:
  1. Has a ``name`` (matches its key in ``config/models.yaml``).
  2. Owns an :class:`LLMClient` and an :class:`AgentLLMConfig`.
  3. Loads its Jinja2 prompt template from ``config/prompts/<name>.j2``.
  4. Exposes a typed ``run()`` method (defined in concrete subclasses).
  5. Logs every call to ``agent_calls`` via :meth:`log_call`.

Prompts MUST live in ``config/prompts/*.j2``. Hardcoding prompt text in
Python is explicitly banned (see ``CLAUDE.md``).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar
from uuid import UUID

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from pydantic import BaseModel, ValidationError

from career_coach.db import get_pool
from career_coach.llm.client import LLMClient, LLMResponse, Message
from career_coach.llm.factory import AgentLLMConfig, LLMFactory

logger = logging.getLogger("career_coach.agents.base")

ModelT = TypeVar("ModelT", bound=BaseModel)

_RETRY_TEMPLATE = "_retry_json.j2"


@dataclass(slots=True)
class StructuredResult(Generic[ModelT]):
    """Outcome of :meth:`Agent.run_structured`."""

    value: ModelT
    tokens_in: int
    tokens_out: int
    retry_count: int
    fallback_reason: str | None


_PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"


def _build_jinja_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_PROMPTS_DIR)),
        autoescape=select_autoescape([]),  # no HTML escaping for LLM prompts
        undefined=StrictUndefined,  # fail loudly on missing variables
        trim_blocks=True,
        lstrip_blocks=True,
    )


_JINJA_ENV = _build_jinja_env()


async def log_agent_call(
    *,
    agent_name: str,
    model_used: str | None,
    turn_id: UUID | None,
    user_id: UUID | None = None,
    input_payload: dict[str, Any],
    output_payload: dict[str, Any] | None,
    latency_ms: int,
    tokens_in: int | None,
    tokens_out: int | None,
    error: str | None = None,
    retry_count: int = 0,
    fallback_reason: str | None = None,
) -> None:
    """Write a row to ``agent_calls``.

    This standalone function allows non-LLM components (e.g. the web search
    adapter) to log calls without subclassing :class:`Agent`. :meth:`Agent.log_call`
    delegates to this function.

    Payloads are round-tripped through JSON to coerce non-serialisable types
    (UUID, datetime, …) to strings before asyncpg's JSONB codec sees them.

    ``user_id`` is stored alongside ``turn_id`` so per-user token aggregation
    is possible even when ``turn_id`` is ``NULL`` (all pre-persist agent calls).
    """
    pool = await get_pool()
    safe_input = _jsonify(input_payload)
    safe_output = _jsonify(output_payload) if output_payload is not None else None
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO agent_calls
                (turn_id, user_id, agent_name, model_used, input_payload, output_payload,
                 latency_ms, tokens_in, tokens_out, error,
                 retry_count, fallback_reason)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            """,
            turn_id,
            user_id,
            agent_name,
            model_used,
            safe_input,
            safe_output,
            latency_ms,
            tokens_in,
            tokens_out,
            error,
            retry_count,
            fallback_reason,
        )


class Agent:
    """Base class for all career-coach agents.

    Concrete subclasses implement ``run()`` with typed input/output. They call
    :meth:`complete` (which wraps :meth:`LLMClient.complete`) and
    :meth:`log_call` (which writes to ``agent_calls``).
    """

    def __init__(self, name: str, factory: LLMFactory) -> None:
        """Initialise the agent.

        Args:
            name: Key used in ``config/models.yaml`` (e.g. ``"understander"``).
            factory: Shared factory that caches provider clients.
        """
        self.name = name
        self._factory = factory
        self._llm_config: AgentLLMConfig = factory.config_for(name)
        self._client: LLMClient = factory.client_for(name)

    def render_prompt(self, template_name: str, **ctx: Any) -> str:
        """Render a Jinja2 template from ``config/prompts/``.

        Args:
            template_name: Filename relative to ``config/prompts/``,
                e.g. ``"understander.j2"``.
            **ctx: Variables injected into the template.

        Raises:
            jinja2.UndefinedError: If the template references a missing variable.
        """
        template = _JINJA_ENV.get_template(template_name)
        return template.render(**ctx)

    async def complete(
        self,
        messages: Any,
        *,
        response_format: Any = "text",
        think: bool = True,
    ) -> LLMResponse:
        """Run an LLM call using this agent's configured model and defaults.

        ``think=False`` switches reasoning off for a model whose config limits it.
        """
        extra_body = self._llm_config.extra_body
        if not think and extra_body and "reasoning_effort" in extra_body:
            extra_body = {**extra_body, "reasoning_effort": "none"}
        return await self._client.complete(
            messages,
            model=self._llm_config.model,
            temperature=self._llm_config.temperature,
            max_tokens=self._llm_config.max_tokens,
            response_format=response_format,
            extra_body=extra_body,
        )

    async def run_structured(
        self,
        *,
        system_template: str,
        user_template: str,
        context: dict[str, Any],
        output_model: type[ModelT],
        fallback: Callable[[], ModelT],
        turn_id: UUID | None = None,
        user_id: UUID | None = None,
        log_input: dict[str, Any] | None = None,
        partial: bool = False,
    ) -> StructuredResult[ModelT]:
        """Render a system + user prompt pair, call the model, parse JSON.

        One shared path for every v2 agent: stable system prompt first (so
        providers that cache prefixes can reuse it), per-turn context second,
        JSON parsed into ``output_model``, one retry with a schema reminder on
        failure, then ``fallback()``. Every call is logged to ``agent_calls``.

        ``partial`` is for answers that are lists, where most of a list is worth having:
        an answer that hit the token limit keeps every finished item and is not retried.
        """
        messages = [
            Message(role="system", content=self.render_prompt(system_template, **context)),
            Message(role="user", content=self.render_prompt(user_template, **context)),
        ]
        t0 = self.now_ms()
        tokens_in = 0
        tokens_out = 0
        retry_count = 0
        fallback_reason: str | None = None
        error: str | None = None

        def read(text: str) -> ModelT:
            return parse_json_model((partial and finished_part(text)) or text, output_model)

        response = await self.complete(messages, response_format="json")
        tokens_in += response.tokens_in or 0
        tokens_out += response.tokens_out or 0
        try:
            value = read(response.text)
        except (json.JSONDecodeError, ValidationError, ValueError) as first:
            logger.warning("%s: parse failed (%s); retrying once.", self.name, first)
            retry_count = 1
            reminder = self.render_prompt(
                _RETRY_TEMPLATE, schema=json.dumps(output_model.model_json_schema())
            )
            retry_messages = [
                *messages,
                Message(role="assistant", content=response.text or "(empty response)"),
                Message(role="user", content=reminder),
            ]
            # An empty answer means the reasoning used up every token: do not reason again.
            response = await self.complete(
                retry_messages, response_format="json", think=bool(response.text)
            )
            tokens_in += response.tokens_in or 0
            tokens_out += response.tokens_out or 0
            try:
                value = read(response.text)
            except (json.JSONDecodeError, ValidationError, ValueError) as second:
                logger.warning("%s: parse failed after retry (%s); fallback.", self.name, second)
                error = str(second)[:2000]
                fallback_reason = "retry_exhausted"
                value = fallback()

        await self.log_call(
            turn_id=turn_id,
            user_id=user_id,
            input_payload=log_input if log_input is not None else {},
            output_payload=value.model_dump(mode="json"),
            latency_ms=self.now_ms() - t0,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            error=error,
            retry_count=retry_count,
            fallback_reason=fallback_reason,
        )
        return StructuredResult(
            value=value,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            retry_count=retry_count,
            fallback_reason=fallback_reason,
        )

    async def log_call(
        self,
        *,
        turn_id: UUID | None,
        user_id: UUID | None = None,
        input_payload: dict[str, Any],
        output_payload: dict[str, Any] | None,
        latency_ms: int,
        tokens_in: int | None,
        tokens_out: int | None,
        error: str | None = None,
        retry_count: int = 0,
        fallback_reason: str | None = None,
    ) -> None:
        """Append a row to ``agent_calls`` for observability.

        Delegates to the module-level :func:`log_agent_call` function.

        Args:
            user_id: Owning user; stored so per-user token aggregation works
                even when ``turn_id`` is ``NULL`` (pre-persist calls).
            retry_count: Number of retry attempts made (0 = first attempt succeeded).
            fallback_reason: Populated when a fallback path was used, e.g.
                ``"empty_llm_response"``, ``"schema_validation_failed"``,
                ``"retry_exhausted"``.  ``None`` means the happy path was taken.
        """
        await log_agent_call(
            agent_name=self.name,
            model_used=self._llm_config.model,
            turn_id=turn_id,
            user_id=user_id,
            input_payload=input_payload,
            output_payload=output_payload,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            error=error,
            retry_count=retry_count,
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def now_ms() -> int:
        """Wall-clock time in milliseconds for latency measurement.

        Uses ``perf_counter_ns`` so two calls within the same millisecond
        still produce a measurable non-zero difference.
        """
        return time.perf_counter_ns() // 1_000_000


def parse_json_model(raw: str, model: type[ModelT]) -> ModelT:
    """Parse ``raw`` LLM output into ``model``, tolerating code fences and prose.

    Strips Markdown fences; if the text is not pure JSON, falls back to the
    last balanced ``{...}`` object in it.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty response")
    if text.startswith("```"):
        text = "\n".join(line for line in text.splitlines() if not line.startswith("```"))
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(text[start : end + 1])
    return model.model_validate(data)


def finished_part(raw: str) -> str | None:
    """The part of a JSON answer that was finished before it was cut off.

    Keeps everything up to the last complete object in a list and closes what is open.
    None when the answer was not cut off, or holds no complete object.
    """
    text = raw[max(raw.find("{"), 0) :]
    closers: list[str] = []
    best: tuple[int, str] | None = None
    quoted = escaped = False
    for i, c in enumerate(text):
        if quoted:
            quoted = escaped or c != '"'
            escaped = c == "\\" and not escaped
        elif c == '"':
            quoted = True
        elif c in "{[":
            closers.append("}" if c == "{" else "]")
        elif c in "}]":
            if not closers or closers.pop() != c:
                return None
            if not closers:
                return None
            if c == "}" and closers[-1] == "]":
                best = (i + 1, "".join(reversed(closers)))
    return text[: best[0]] + best[1] if best else None


def _jsonify(data: dict[str, Any]) -> dict[str, Any]:
    """Round-trip through JSON to coerce UUID/datetime to strings."""
    result: dict[str, Any] = json.loads(json.dumps(data, default=str))
    return result
