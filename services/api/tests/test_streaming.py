from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

import pytest
from aegon_api.app import create_app
from aegon_api.graph.state import AgentState, ServerContext
from aegon_api.sessions import InMemorySessionStore
from aegon_api.settings import ApiSettings, Environment, TenantKeyGrant
from aegon_api.streaming import ChatStreamService, GraphUpdate, LangGraphExecutor, StreamConfig
from aegon_common.models import (
    ChatRequest,
    Citation,
    DoneEvent,
    ErrorCode,
    ErrorEvent,
    Evidence,
    QuoteSpan,
    StepEvent,
    StreamEvent,
    TokenEvent,
)
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableConfig
from pydantic import TypeAdapter

TENANT_KEY = "test-tenant-key"
ORIGIN = "https://host.example"
ANSWER = "The approved retention period is 30 days."


def _citation() -> Citation:
    return Citation(
        chunk_id="chunk-1",
        source_uri="https://example.test/guide",
        locator="section:1",
        quote_span=QuoteSpan(start=0, end=len(ANSWER)),
    )


def _evidence() -> Evidence:
    return Evidence(citation=_citation(), text=ANSWER, relevance_score=0.9)


def _updates() -> tuple[GraphUpdate, ...]:
    return (
        {"retrieve": {"guarded_evidence": [_evidence()]}},
        {"generate": {}},
        {
            "verify": {
                "answer": ANSWER,
                "answer_citations": [_citation()],
                "verification": "pass",
            }
        },
        {"output_guard": {"final_output": ANSWER}},
    )


class _ScriptedExecutor:
    def __init__(
        self,
        updates: Sequence[GraphUpdate] = (),
        *,
        delay_seconds: float = 0,
        failure: Exception | None = None,
        wait_forever: bool = False,
    ) -> None:
        self.updates = updates
        self.delay_seconds = delay_seconds
        self.failure = failure
        self.wait_forever = wait_forever
        self.cancelled = asyncio.Event()

    async def stream(
        self,
        state: AgentState,
        config: RunnableConfig,
    ) -> AsyncIterator[GraphUpdate]:
        del state, config
        try:
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)
            for update in self.updates:
                yield update
            if self.failure is not None:
                raise self.failure
            if self.wait_forever:
                await asyncio.Event().wait()
        finally:
            self.cancelled.set()


class _CompiledGraph:
    def __init__(self, updates: Sequence[GraphUpdate]) -> None:
        self.updates = updates
        self.stream_mode: str | None = None

    async def astream(
        self,
        state: AgentState,
        config: RunnableConfig,
        *,
        stream_mode: str,
    ) -> AsyncIterator[object]:
        del state, config
        self.stream_mode = stream_mode
        for update in self.updates:
            yield update


def _context() -> ServerContext:
    return ServerContext(
        tenant_id="tenant-a",
        scopes=("chat:read",),
        session_id="session-1",
        conversation_id="conversation-1",
    )


async def _collect(service: ChatStreamService) -> list[StreamEvent | None]:
    return [
        event
        async for event in service.events(
            ChatRequest(question="What is the retention period?"),
            _context(),
            "response-1",
        )
    ]


def test_stream_orders_steps_after_verification_before_done() -> None:
    events = asyncio.run(_collect(ChatStreamService(_ScriptedExecutor(_updates()))))

    assert [event.type for event in events if event is not None] == [
        "step",
        "step",
        "token",
        "citation",
        "done",
    ]
    assert [event.step for event in events if isinstance(event, StepEvent)] == [
        "retrieving",
        "verifying",
    ]
    token = next(event for event in events if isinstance(event, TokenEvent))
    done = next(event for event in events if isinstance(event, DoneEvent))
    assert token == TokenEvent(token=ANSWER, unverified=False)
    assert done.response.answer == ANSWER
    assert done.response.evidence == (_evidence(),)


def test_disabled_verification_marks_tokens_unverified() -> None:
    service = ChatStreamService(
        _ScriptedExecutor(_updates()),
        StreamConfig(verification_enabled=False),
    )

    events = asyncio.run(_collect(service))

    token = next(event for event in events if isinstance(event, TokenEvent))
    assert token.unverified is True


def test_langgraph_executor_requests_update_stream() -> None:
    graph = _CompiledGraph(_updates())

    events = asyncio.run(_collect(ChatStreamService(LangGraphExecutor(graph))))

    assert graph.stream_mode == "updates"
    assert isinstance(events[-1], DoneEvent)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"queue_capacity": 0}, "queue_capacity must be between 1 and 1024"),
        ({"heartbeat_seconds": 0}, "heartbeat_seconds must be positive"),
        ({"turn_deadline_seconds": 0}, "turn_deadline_seconds must be positive"),
    ],
)
def test_stream_config_rejects_invalid_bounds(
    overrides: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        StreamConfig(**overrides)  # pyright: ignore[reportArgumentType]


def test_midstream_failure_emits_only_safe_error_code() -> None:
    executor = _ScriptedExecutor(
        ({"retrieve": {}},),
        failure=RuntimeError("sensitive provider detail"),
    )

    events = asyncio.run(_collect(ChatStreamService(executor)))

    assert events == [
        StepEvent(step="retrieving"),
        ErrorEvent(code=ErrorCode.INTERNAL_ERROR),
    ]
    assert ErrorEvent(code=ErrorCode.INTERNAL_ERROR).model_dump() == {
        "type": "error",
        "code": ErrorCode.INTERNAL_ERROR,
    }


def test_stream_without_completion_update_ends_cleanly() -> None:
    events = asyncio.run(_collect(ChatStreamService(_ScriptedExecutor(({"retrieve": {}},)))))

    assert events == [StepEvent(step="retrieving")]


def test_completion_without_final_output_emits_internal_error() -> None:
    events = asyncio.run(_collect(ChatStreamService(_ScriptedExecutor(({"output_guard": {}},)))))

    assert events == [ErrorEvent(code=ErrorCode.INTERNAL_ERROR)]


def test_heartbeat_is_emitted_while_graph_is_idle() -> None:
    service = ChatStreamService(
        _ScriptedExecutor(_updates(), delay_seconds=0.03),
        StreamConfig(heartbeat_seconds=0.005),
    )

    async def first_frame() -> str:
        frames = service.sse(
            ChatRequest(question="What is the retention period?"),
            _context(),
            "response-1",
        )
        try:
            return await anext(frames)
        finally:
            await frames.aclose()

    assert asyncio.run(first_frame()) == ": heartbeat\n\n"


def test_turn_deadline_maps_to_timeout_code() -> None:
    service = ChatStreamService(
        _ScriptedExecutor(wait_forever=True),
        StreamConfig(heartbeat_seconds=1, turn_deadline_seconds=0.01),
    )

    events = asyncio.run(_collect(service))

    assert events == [ErrorEvent(code=ErrorCode.TIMEOUT)]


def test_client_close_cancels_graph_and_releases_resources() -> None:
    executor = _ScriptedExecutor(({"retrieve": {}},), wait_forever=True)
    service = ChatStreamService(executor)

    async def consume_then_close() -> None:
        events = service.events(
            ChatRequest(question="What is the retention period?"),
            _context(),
            "response-1",
        )
        assert await anext(events) == StepEvent(step="retrieving")
        await events.aclose()
        await asyncio.wait_for(executor.cancelled.wait(), timeout=0.1)

    asyncio.run(consume_then_close())


def test_python_stream_matches_typescript_sdk_fixtures() -> None:
    fixture = (
        Path(__file__).parents[3]
        / "packages"
        / "typescript"
        / "client-sdk"
        / "tests"
        / "fixtures"
        / "sse-events.json"
    )
    payloads = json.loads(fixture.read_text(encoding="utf-8"))
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)

    parsed = [adapter.validate_python(payload) for payload in payloads]

    assert [event.type for event in parsed] == [
        "step",
        "step",
        "token",
        "citation",
        "done",
        "error",
    ]


def _settings(
    *,
    scopes: tuple[str, ...] = ("chat:read",),
    **overrides: object,
) -> ApiSettings:
    values: dict[str, object] = {
        "environment": Environment.TEST,
        "allowed_origins": (ORIGIN,),
        "tenant_keys": (
            TenantKeyGrant(
                tenant_id="tenant-a",
                key_sha256=hashlib.sha256(TENANT_KEY.encode()).hexdigest(),
                scopes=scopes,
            ),
        ),
    }
    values.update(overrides)
    return ApiSettings(**values)  # pyright: ignore[reportArgumentType]


def _authenticated_client(
    executor: _ScriptedExecutor | None,
    *,
    settings: ApiSettings | None = None,
) -> tuple[TestClient, Mapping[str, str]]:
    client = TestClient(
        create_app(settings or _settings(), InMemorySessionStore(), executor),
        base_url="https://api.example",
    )
    exchange = client.post(
        "/v1/sessions",
        headers={"Authorization": f"AegonKey {TENANT_KEY}", "Origin": ORIGIN},
    )
    return client, {
        "Origin": ORIGIN,
        "X-CSRF-Token": exchange.json()["csrf_token"],
    }


def test_chat_endpoints_return_final_response_and_proxy_safe_stream() -> None:
    client, headers = _authenticated_client(_ScriptedExecutor(_updates()))

    response = client.post(
        "/api/chat",
        json={"question": "What is the retention period?"},
        headers=headers,
    )
    streamed = client.post(
        "/api/chat/stream",
        json={"question": "What is the retention period?"},
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["answer"] == ANSWER
    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert streamed.headers["cache-control"] == "no-cache, no-transform"
    assert streamed.headers["x-accel-buffering"] == "no"
    assert "event: done" in streamed.text


def test_chat_requires_execution_service_and_chat_scope() -> None:
    unconfigured_client, unconfigured_headers = _authenticated_client(None)
    forbidden_client, forbidden_headers = _authenticated_client(
        _ScriptedExecutor(_updates()),
        settings=_settings(scopes=("sessions:read",)),
    )

    unconfigured = unconfigured_client.post(
        "/api/chat",
        json={"question": "What is the retention period?"},
        headers=unconfigured_headers,
    )
    forbidden = forbidden_client.post(
        "/api/chat",
        json={"question": "What is the retention period?"},
        headers=forbidden_headers,
    )

    assert unconfigured.status_code == 503
    assert unconfigured.json()["error"]["code"] == "dependency_unavailable"
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["message"] == "Chat scope is required."


@pytest.mark.parametrize(
    ("executor", "expected_status", "expected_code"),
    [
        (_ScriptedExecutor(failure=RuntimeError("provider failed")), 500, "internal_error"),
        (_ScriptedExecutor(), 500, "internal_error"),
    ],
)
def test_chat_maps_incomplete_execution_to_public_errors(
    executor: _ScriptedExecutor,
    expected_status: int,
    expected_code: str,
) -> None:
    client, headers = _authenticated_client(executor)

    response = client.post(
        "/api/chat",
        json={"question": "What is the retention period?"},
        headers=headers,
    )

    assert response.status_code == expected_status
    assert response.json()["error"]["code"] == expected_code


def test_chat_maps_turn_deadline_to_gateway_timeout() -> None:
    client, headers = _authenticated_client(
        _ScriptedExecutor(wait_forever=True),
        settings=_settings(stream_turn_deadline_seconds=0.01),
    )

    response = client.post(
        "/api/chat",
        json={"question": "What is the retention period?"},
        headers=headers,
    )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "timeout"
