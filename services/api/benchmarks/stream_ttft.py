"""Benchmark verified stream time-to-first-token with FakeLlm or local Ollama."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from aegon_api.graph import (
    FakeLlm,
    GraphDependencies,
    OllamaClient,
    ServerContext,
    build_graph,
)
from aegon_api.graph.state import AgentState
from aegon_api.ir import GradeConfig, RewriteConfig
from aegon_api.llm import LlmClient
from aegon_api.streaming import (
    ChatStreamService,
    CompiledGraphStream,
    LangGraphExecutor,
    StreamConfig,
)
from aegon_common.embeddings import HashingEmbedder, HashingEmbedderConfig
from aegon_common.models import ChatRequest, Citation, Evidence, QuoteSpan, TokenEvent
from langchain_core.runnables import RunnableConfig

ANSWER = "The approved retention period is 30 days."
FAKE_TTFT_GATE_MS = 1_500.0


class EvidenceExecutor:
    """Inject deterministic approved evidence before executing the real graph."""

    def __init__(self, graph: CompiledGraphStream) -> None:
        self._executor = LangGraphExecutor(graph)

    async def stream(
        self,
        state: AgentState,
        config: RunnableConfig,
    ):
        state["evidence"] = [_evidence()]
        async for update in self._executor.stream(state, config):
            yield update


def _evidence() -> Evidence:
    return Evidence(
        citation=Citation(
            chunk_id="retention",
            source_uri="https://example.test/policy",
            locator="section:retention",
            quote_span=QuoteSpan(start=0, end=len(ANSWER)),
        ),
        text=ANSWER,
        relevance_score=1,
    )


def _percentile(samples: Sequence[float], percentile: float) -> float:
    ordered = sorted(samples)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


async def run_benchmark(
    *,
    provider: str,
    model: str,
    samples: int,
    warmup: int,
) -> dict[str, object]:
    llm: LlmClient = FakeLlm() if provider == "fake" else OllamaClient(model=model)
    graph = build_graph(
        GraphDependencies(
            llm=llm,
            embedder=HashingEmbedder(HashingEmbedderConfig(dim=32)),
            rewrite_config=RewriteConfig(enabled=False),
            grade_config=GradeConfig(use_llm_judge=False),
        )
    )
    service = ChatStreamService(
        EvidenceExecutor(graph),  # pyright: ignore[reportArgumentType]
        StreamConfig(heartbeat_seconds=15, turn_deadline_seconds=120),
    )
    request = ChatRequest(question="What is the approved retention period?")
    ttft_samples: list[float] = []
    total_samples: list[float] = []
    for index in range(samples + warmup):
        context = ServerContext(
            tenant_id="benchmark",
            scopes=("chat:read",),
            session_id="benchmark-session",
            conversation_id=f"turn-{index}",
        )
        started = time.perf_counter()
        first_token_at: float | None = None
        async for event in service.events(request, context, f"response-{index}"):
            if isinstance(event, TokenEvent) and first_token_at is None:
                first_token_at = time.perf_counter()
        completed = time.perf_counter()
        if first_token_at is None:
            raise RuntimeError("benchmark turn completed without a token event")
        if index >= warmup:
            ttft_samples.append((first_token_at - started) * 1_000)
            total_samples.append((completed - started) * 1_000)
    return {
        "provider": provider,
        "model": "deterministic-fake" if provider == "fake" else model,
        "samples": samples,
        "warmup": warmup,
        "python": platform.python_version(),
        "ttft_ms": {
            "p50": round(statistics.median(ttft_samples), 3),
            "p95": round(_percentile(ttft_samples, 0.95), 3),
            "max": round(max(ttft_samples), 3),
        },
        "total_ms": {
            "p50": round(statistics.median(total_samples), 3),
            "p95": round(_percentile(total_samples, 0.95), 3),
            "max": round(max(total_samples), 3),
        },
        "fake_ttft_gate_ms": FAKE_TTFT_GATE_MS if provider == "fake" else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=("fake", "ollama"), default="fake")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0:
        parser.error("samples must be positive and warmup must be non-negative")
    result = asyncio.run(
        run_benchmark(
            provider=args.provider,
            model=args.model,
            samples=args.samples,
            warmup=args.warmup,
        )
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    ttft = cast(dict[str, float], result["ttft_ms"])
    if args.provider == "fake" and ttft["p95"] >= FAKE_TTFT_GATE_MS:
        raise SystemExit("FakeLlm TTFT p95 exceeded 1500 ms")


if __name__ == "__main__":
    main()
