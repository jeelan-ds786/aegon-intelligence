# Chat streaming API

The authenticated chat API exposes the same verified result through two POST
endpoints:

- `/api/chat` returns one `ChatResponse`.
- `/api/chat/stream` returns Server-Sent Events (SSE).

Both endpoints accept the shared `ChatRequest` contract. Browser requests require
the opaque session cookie, a trusted `Origin`, and matching CSRF cookie/header.
Tenant identity and scopes come only from the authenticated server session.

## Stream contract

Each application event uses an SSE `event` field matching its JSON `type`:
`step`, `token`, `citation`, `suggestion`, `error`, or `done`.

```text
event: step
data: {"type":"step","step":"retrieving"}

event: token
data: {"type":"token","token":"Grounded answer.","unverified":false}
```

The normal order is:

1. `step: retrieving`;
2. `step: verifying`;
3. one or more verified `token` events;
4. zero or more `citation` and `suggestion` events; and
5. exactly one `done` event containing the final `ChatResponse`.

Answer content and citations are held until verification and the output guard
complete. If verification is explicitly disabled by server configuration, token
events set `unverified: true`. Error events contain only a stable `ErrorCode`;
provider messages, prompts, evidence, and exception details are never sent on the
stream.

Heartbeat frames are SSE comments and are not application events:

```text
: heartbeat
```

They are emitted every 15 seconds while the graph is idle. Responses set
`Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, and
`Connection: keep-alive`.

## Backpressure, cancellation, and deadlines

Graph updates cross a bounded queue whose default capacity is 16. A slow client
therefore blocks graph production instead of allowing memory growth. Closing the
HTTP connection cancels the producer task; cancellation propagates into the
LangGraph async iterator so model, retrieval, and checkpoint resources can be
released.

Each turn has a server-owned deadline of 60 seconds by default. Deadline expiry
emits `{"type":"error","code":"timeout"}`. Unexpected graph failures are logged
without content and emit `internal_error`.

The queue capacity, heartbeat interval, and turn deadline are configured with:

- `AEGON_STREAM_QUEUE_CAPACITY`
- `AEGON_STREAM_HEARTBEAT_SECONDS`
- `AEGON_STREAM_TURN_DEADLINE_SECONDS`

Resume tokens are not implemented in Task 16. Clients should start a new turn
after an interrupted stream; durable LangGraph checkpoints remain available for
future resume support.

## Benchmarks

The required deterministic benchmark executes the real graph with `FakeLlm`,
approved synthetic evidence, verification, output guarding, and SSE event
mapping:

```shell
.venv/bin/python services/api/benchmarks/stream_ttft.py \
  --provider fake \
  --output services/api/benchmarks/results/fake-stream.json
```

The command exits non-zero when token TTFT p95 is at least 1.5 seconds.

The Ollama benchmark is opt-in and never runs in required PR CI. It uses the
pinned `qwen3:8b` model tag and records both token TTFT and total latency:

```shell
ollama pull qwen3:8b
.venv/bin/python services/api/benchmarks/stream_ttft.py \
  --provider ollama \
  --model qwen3:8b \
  --output services/api/benchmarks/results/ollama-qwen3-8b.json
```

Machine speed, quantization, Ollama version, and model digest affect local
results. Record those details alongside any published Ollama result.
