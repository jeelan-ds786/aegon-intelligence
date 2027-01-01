# Capability registry

The capability registry is the single invocation boundary shared by REST and future agent and
MCP transports. A capability declares a stable dotted name, semantic version, required scopes,
timeout, side-effect category, and Pydantic input and output contracts.

```python
@capability(
    name="docs.search",
    version="1.0.0",
    scopes=("docs:read",),
    timeout_s=2,
    side_effect=SideEffect.READ,
    input=SearchInput,
    output=SearchOutput,
)
async def search(context: CapabilityContext, arguments: SearchInput) -> SearchOutput: ...


registry = CapabilityRegistry()
registry.register(search)
registry.freeze()
```

Registration is construction-time only. Duplicate names are rejected, and `freeze()` replaces
the mutable registration map with an immutable view before traffic is served. Invocations can
then run concurrently without mutating registry state.

## Invocation pipeline

Every transport calls `CapabilityRegistry.invoke()`:

1. Resolve the registered name.
2. Validate untrusted input with the declared Pydantic model.
3. Check required scopes against the server-derived `CapabilityContext`.
4. Require a bounded `Idempotency-Key` for `write` capabilities.
5. Enforce the declared timeout.
6. Execute the async implementation.
7. Validate the output model before returning serialized JSON.
8. Convert failures to the shared stable `ErrorCode` taxonomy.

Tenant, user, session, identity, and scope fields are forbidden in input contracts. They are
available only through `CapabilityContext`, which the authenticated server boundary constructs.
Client-supplied identity headers or JSON fields therefore cannot alter capability authority.

Handlers may raise `CapabilityInvocationError` for an expected stable failure. Invalid input is
`invalid_arguments`, missing scope is `unauthorized`, an unknown name is `not_found`, deadline
expiry is `timeout`, invalid handler output and unexpected exceptions are `internal_error`.
Transports preserve other explicit stable codes such as `rate_limited`, `refused`, and
`dependency_unavailable`.

Raw arguments and results are never logged or attached to traces. Failure logs include only the
capability name and exception class.

## REST API

`GET /api/capabilities` requires an authenticated session and returns deterministic JSON Schemas
for each capability. `POST /api/capabilities/{name}` requires the normal trusted Origin, session,
and CSRF checks. The request body is the capability input object. Write capabilities also require
the `Idempotency-Key` header.

The discovery schema is suitable for generated clients and future MCP tool descriptions.
Capability implementations remain transport-independent and must not import FastAPI or MCP.

The default API factory loads the [built-in tool catalog](catalog.md). The capability metadata
includes `parallel_safe`, defaulting to `false` unless the implementation explicitly opts in.
The built-ins use a concurrent-read client and make no network calls with the default fixtures.
Hosts can supply an explicit registry to replace the defaults.
