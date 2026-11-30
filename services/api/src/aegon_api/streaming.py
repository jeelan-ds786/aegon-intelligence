"""Bounded graph streaming and Server-Sent Event serialization."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol, cast

from aegon_common.models import (
    ChatRequest,
    ChatResponse,
    Citation,
    CitationEvent,
    DoneEvent,
    ErrorCode,
    ErrorEvent,
    Evidence,
    StepEvent,
    StreamEvent,
    SuggestionEvent,
    TokenEvent,
)
from langchain_core.runnables import RunnableConfig

from aegon_api.graph.state import AgentState, ServerContext, create_initial_state

logger = logging.getLogger(__name__)

type GraphUpdate = Mapping[str, Mapping[str, object]]
type QueueItem = GraphUpdate | ErrorCode | None


class GraphExecutor(Protocol):
    """Minimal graph execution boundary used by HTTP transports."""

    def stream(
        self,
        state: AgentState,
        config: RunnableConfig,
    ) -> AsyncIterator[GraphUpdate]: ...


class CompiledGraphStream(Protocol):
    """Typed subset of a compiled LangGraph used by the adapter."""

    def astream(
        self,
        state: AgentState,
        config: RunnableConfig,
        *,
        stream_mode: str,
    ) -> AsyncIterator[object]: ...


class LangGraphExecutor:
    """Adapt a compiled LangGraph to the transport execution boundary."""

    def __init__(self, graph: CompiledGraphStream) -> None:
        self._graph = graph

    async def stream(
        self,
        state: AgentState,
        config: RunnableConfig,
    ) -> AsyncIterator[GraphUpdate]:
        stream = self._graph.astream(state, config, stream_mode="updates")
        async for update in stream:
            yield cast(GraphUpdate, update)


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """Resource bounds and behavior for one streamed turn."""

    queue_capacity: int = 16
    heartbeat_seconds: float = 15.0
    turn_deadline_seconds: float = 60.0
    verification_enabled: bool = True

    def __post_init__(self) -> None:
        if self.queue_capacity < 1 or self.queue_capacity > 1_024:
            raise ValueError("queue_capacity must be between 1 and 1024")
        if self.heartbeat_seconds <= 0:
            raise ValueError("heartbeat_seconds must be positive")
        if self.turn_deadline_seconds <= 0:
            raise ValueError("turn_deadline_seconds must be positive")


class ChatStreamService:
    """Map graph updates to ordered public events with bounded buffering."""

    def __init__(self, executor: GraphExecutor, config: StreamConfig | None = None) -> None:
        self._executor = executor
        self._config = config or StreamConfig()

    async def events(
        self,
        request: ChatRequest,
        context: ServerContext,
        response_id: str,
    ) -> AsyncGenerator[StreamEvent | None]:
        queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=self._config.queue_capacity)
        producer = asyncio.create_task(
            self._produce(queue, request, context),
            name=f"chat-stream-{response_id}",
        )
        state: dict[str, object] = {}
        emitted_steps: set[str] = set()
        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        queue.get(),
                        timeout=self._config.heartbeat_seconds,
                    )
                except TimeoutError:
                    yield None
                    continue
                if item is None:
                    break
                if isinstance(item, ErrorCode):
                    yield ErrorEvent(code=item)
                    break
                for node_name, update in item.items():
                    state.update(update)
                    step = _step_for_node(node_name)
                    if step is not None and step not in emitted_steps:
                        emitted_steps.add(step)
                        yield StepEvent(step=step)
                    if node_name in {"output_guard", "refuse", "escalate"}:
                        for event in _completion_events(
                            state,
                            response_id,
                            unverified=not self._config.verification_enabled,
                        ):
                            yield event
                        return
        finally:
            if not producer.done():
                producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer

    async def sse(
        self,
        request: ChatRequest,
        context: ServerContext,
        response_id: str,
    ) -> AsyncGenerator[str]:
        """Serialize public events and heartbeat comments as SSE frames."""

        async for event in self.events(request, context, response_id):
            if event is None:
                yield ": heartbeat\n\n"
                continue
            yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"

    async def _produce(
        self,
        queue: asyncio.Queue[QueueItem],
        request: ChatRequest,
        context: ServerContext,
    ) -> None:
        from aegon_api.graph import execution_config

        state = create_initial_state(
            context=context,
            question=request.question,
            attachment_media_types=tuple(item.media_type for item in request.attachments),
        )
        try:
            async with asyncio.timeout(self._config.turn_deadline_seconds):
                async for update in self._executor.stream(state, execution_config(context)):
                    await queue.put(update)
        except TimeoutError:
            await queue.put(ErrorCode.TIMEOUT)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Graph stream failed",
                extra={"tenant_id": context.tenant_id, "conversation_id": context.conversation_id},
            )
            await queue.put(ErrorCode.INTERNAL_ERROR)
        finally:
            await queue.put(None)


def _step_for_node(node_name: str) -> str | None:
    if node_name == "retrieve":
        return "retrieving"
    if node_name == "generate":
        return "verifying"
    return None


def _completion_events(
    state: Mapping[str, object],
    response_id: str,
    *,
    unverified: bool,
) -> tuple[StreamEvent, ...]:
    answer = state.get("final_output")
    if not isinstance(answer, str) or not answer:
        return (ErrorEvent(code=ErrorCode.INTERNAL_ERROR),)

    citations = tuple(
        citation
        for citation in cast(list[object], state.get("answer_citations", []))
        if isinstance(citation, Citation)
    )
    evidence_by_id = {
        item.citation.chunk_id: item
        for item in cast(list[object], state.get("guarded_evidence", []))
        if isinstance(item, Evidence)
    }
    response_evidence = tuple(
        evidence_by_id[citation.chunk_id].model_copy(update={"citation": citation})
        for citation in citations
        if citation.chunk_id in evidence_by_id
    )
    suggestions = tuple(
        item
        for item in cast(list[object], state.get("suggestions", []))
        if isinstance(item, str) and item
    )
    response = ChatResponse(
        id=response_id,
        answer=answer,
        evidence=response_evidence,
        suggestions=suggestions,
    )
    events: list[StreamEvent] = [TokenEvent(token=answer, unverified=unverified)]
    events.extend(CitationEvent(citation=citation) for citation in citations)
    events.extend(SuggestionEvent(suggestion=suggestion) for suggestion in suggestions)
    events.append(DoneEvent(response=response))
    return tuple(events)
