from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import cast

import pytest
from aegon_api.app import create_app
from aegon_api.capabilities import (
    Capability,
    CapabilityContext,
    CapabilityInvocationError,
    CapabilityRegistry,
    SideEffect,
    capability,
)
from aegon_api.sessions import InMemorySessionStore
from aegon_api.settings import ApiSettings, Environment, TenantKeyGrant
from aegon_common.models import ContractModel, ErrorCode
from fastapi.testclient import TestClient
from pydantic import Field

TENANT_KEY = "capability-test-key"
ORIGIN = "https://host.example"
SNAPSHOT = Path(__file__).parent / "snapshots" / "capabilities.json"


class EchoInput(ContractModel):
    text: str = Field(min_length=1, max_length=32)


class EchoOutput(ContractModel):
    echoed: str
    tenant: str


@capability(
    name="test.echo",
    version="1.0.0",
    scopes=("tools:read",),
    timeout_s=1,
    side_effect=SideEffect.READ,
    input=EchoInput,
    output=EchoOutput,
)
async def echo(context: CapabilityContext, arguments: EchoInput) -> EchoOutput:
    return EchoOutput(echoed=arguments.text, tenant=context.tenant_id)


def _context(*scopes: str) -> CapabilityContext:
    return CapabilityContext(
        tenant_id="tenant-a",
        scopes=frozenset(scopes),
        session_id="session-a",
        request_id="request-a",
    )


def _registry(*entries: Capability) -> CapabilityRegistry:
    registry = CapabilityRegistry()
    for entry in entries:
        registry.register(entry)
    registry.freeze()
    return registry


def _settings() -> ApiSettings:
    return ApiSettings(
        environment=Environment.TEST,
        allowed_origins=(ORIGIN,),
        tenant_keys=(
            TenantKeyGrant(
                tenant_id="tenant-a",
                key_sha256=hashlib.sha256(TENANT_KEY.encode()).hexdigest(),
                scopes=("tools:read",),
            ),
        ),
    )


def _client(registry: CapabilityRegistry | None = None) -> tuple[TestClient, str]:
    client = TestClient(
        create_app(_settings(), InMemorySessionStore(), capability_registry=registry),
        base_url="https://api.example",
    )
    response = client.post(
        "/v1/sessions",
        headers={"Authorization": f"AegonKey {TENANT_KEY}", "Origin": ORIGIN},
    )
    assert response.status_code == 201
    return client, cast(str, response.json()["csrf_token"])


def test_default_registry_is_discoverable_and_invocable_via_rest() -> None:
    client, csrf_token = _client()
    listed = client.get("/api/capabilities")
    assert listed.status_code == 200
    docs_search = next(schema for schema in listed.json() if schema["name"] == "docs.search")
    assert docs_search["parallel_safe"] is True
    response = client.post(
        "/api/capabilities/docs.search",
        json={"query": "getting started"},
        headers={"Origin": ORIGIN, "X-CSRF-Token": csrf_token},
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["id"] == "getting-started"


def test_registry_validates_authorizes_and_invokes() -> None:
    registry = _registry(echo)

    result = asyncio.run(registry.invoke("test.echo", {"text": "hello"}, _context("tools:read")))

    assert result == {"echoed": "hello", "tenant": "tenant-a"}
    with pytest.raises(CapabilityInvocationError) as invalid:
        asyncio.run(registry.invoke("test.echo", {"text": ""}, _context("tools:read")))
    assert invalid.value.code is ErrorCode.INVALID_ARGUMENTS
    with pytest.raises(CapabilityInvocationError) as denied:
        asyncio.run(registry.invoke("test.echo", {"text": "hello"}, _context("other:read")))
    assert denied.value.code is ErrorCode.UNAUTHORIZED
    with pytest.raises(CapabilityInvocationError) as missing:
        asyncio.run(registry.invoke("missing", {}, _context("tools:read")))
    assert missing.value.code is ErrorCode.NOT_FOUND


def test_timeout_and_output_validation_are_stable_errors() -> None:
    @capability(
        name="test.slow",
        version="1.0.0",
        scopes=("tools:read",),
        timeout_s=0.001,
        side_effect=SideEffect.READ,
        input=EchoInput,
        output=EchoOutput,
    )
    async def slow(_: CapabilityContext, __: EchoInput) -> EchoOutput:
        await asyncio.sleep(0.05)
        return EchoOutput(echoed="late", tenant="tenant-a")

    @capability(
        name="test.invalid_output",
        version="1.0.0",
        scopes=("tools:read",),
        timeout_s=1,
        side_effect=SideEffect.READ,
        input=EchoInput,
        output=EchoOutput,
    )
    async def invalid_output(_: CapabilityContext, __: EchoInput) -> EchoOutput:
        return cast(EchoOutput, {"echoed": "missing tenant"})

    timeout_registry = _registry(slow)
    with pytest.raises(CapabilityInvocationError) as timed_out:
        asyncio.run(timeout_registry.invoke("test.slow", {"text": "hello"}, _context("tools:read")))
    assert timed_out.value.code is ErrorCode.TIMEOUT
    assert timed_out.value.retryable is True

    output_registry = _registry(invalid_output)
    with pytest.raises(CapabilityInvocationError) as invalid:
        asyncio.run(
            output_registry.invoke("test.invalid_output", {"text": "hello"}, _context("tools:read"))
        )
    assert invalid.value.code is ErrorCode.INTERNAL_ERROR


@pytest.mark.parametrize("code", list(ErrorCode))
def test_explicit_capability_errors_preserve_every_stable_code(code: ErrorCode) -> None:
    @capability(
        name="test.failure",
        version="1.0.0",
        scopes=("tools:read",),
        timeout_s=1,
        side_effect=SideEffect.READ,
        input=EchoInput,
        output=EchoOutput,
    )
    async def fail(_: CapabilityContext, __: EchoInput) -> EchoOutput:
        raise CapabilityInvocationError(code, "Safe capability failure.")

    with pytest.raises(CapabilityInvocationError) as caught:
        asyncio.run(
            _registry(fail).invoke("test.failure", {"text": "hello"}, _context("tools:read"))
        )
    assert caught.value.code is code


def test_write_requires_idempotency_key() -> None:
    @capability(
        name="test.write",
        version="1.0.0",
        scopes=("tools:write",),
        timeout_s=1,
        side_effect=SideEffect.WRITE,
        input=EchoInput,
        output=EchoOutput,
    )
    async def write(context: CapabilityContext, arguments: EchoInput) -> EchoOutput:
        return EchoOutput(echoed=arguments.text, tenant=context.tenant_id)

    registry = _registry(write)
    with pytest.raises(CapabilityInvocationError) as missing:
        asyncio.run(registry.invoke("test.write", {"text": "hello"}, _context("tools:write")))
    assert missing.value.code is ErrorCode.INVALID_ARGUMENTS

    result = asyncio.run(
        registry.invoke(
            "test.write",
            {"text": "hello"},
            _context("tools:write"),
            idempotency_key="request-123",
        )
    )
    assert result["echoed"] == "hello"


def test_registration_is_unique_and_registry_is_immutable_after_freeze() -> None:
    registry = CapabilityRegistry()
    registry.register(echo)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(echo)
    registry.freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        registry.register(echo)


def test_server_owned_identity_fields_are_forbidden_in_input_contracts() -> None:
    class UnsafeInput(ContractModel):
        tenant_id: str

    with pytest.raises(ValueError, match="server-owned fields"):

        @capability(
            name="test.unsafe",
            version="1.0.0",
            scopes=("tools:read",),
            timeout_s=1,
            side_effect=SideEffect.READ,
            input=UnsafeInput,
            output=EchoOutput,
        )
        async def unsafe(_: CapabilityContext, __: UnsafeInput) -> EchoOutput:
            return EchoOutput(echoed="unsafe", tenant="tenant-a")


def test_server_owned_identity_fields_are_forbidden_in_nested_input_contracts() -> None:
    class NestedIdentity(ContractModel):
        tenant_id: str

    class UnsafeInput(ContractModel):
        context: NestedIdentity

    with pytest.raises(ValueError, match="tenant_id"):

        @capability(
            name="test.unsafe_nested",
            version="1.0.0",
            scopes=("tools:read",),
            timeout_s=1,
            side_effect=SideEffect.READ,
            input=UnsafeInput,
            output=EchoOutput,
        )
        async def unsafe(_: CapabilityContext, __: UnsafeInput) -> EchoOutput:
            return EchoOutput(echoed="unsafe", tenant="tenant-a")


def test_server_owned_identity_aliases_are_forbidden_in_input_contracts() -> None:
    class UnsafeInput(ContractModel):
        requested_tenant: str = Field(alias="tenant_id")

    with pytest.raises(ValueError, match="tenant_id"):

        @capability(
            name="test.unsafe_alias",
            version="1.0.0",
            scopes=("tools:read",),
            timeout_s=1,
            side_effect=SideEffect.READ,
            input=UnsafeInput,
            output=EchoOutput,
        )
        async def unsafe(_: CapabilityContext, __: UnsafeInput) -> EchoOutput:
            return EchoOutput(echoed="unsafe", tenant="tenant-a")


def test_schema_snapshot() -> None:
    schemas = [schema.model_dump(mode="json") for schema in _registry(echo).schemas()]
    actual = json.dumps(schemas, indent=2, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_CAPABILITY_SNAPSHOT") == "1":
        SNAPSHOT.write_text(actual, encoding="utf-8")
    assert actual == SNAPSHOT.read_text(encoding="utf-8")


def test_rest_discovery_and_invocation_use_server_session_context() -> None:
    client, csrf_token = _client(_registry(echo))

    unauthenticated = TestClient(
        create_app(_settings(), InMemorySessionStore(), capability_registry=_registry(echo)),
        base_url="https://api.example",
    ).get("/api/capabilities")
    discovered = client.get("/api/capabilities")
    invoked = client.post(
        "/api/capabilities/test.echo",
        json={"text": "hello"},
        headers={"Origin": ORIGIN, "X-CSRF-Token": csrf_token},
    )
    injected_identity = client.post(
        "/api/capabilities/test.echo",
        json={"text": "hello", "tenant_id": "tenant-b"},
        headers={"Origin": ORIGIN, "X-CSRF-Token": csrf_token},
    )

    assert unauthenticated.status_code == 401
    assert discovered.status_code == 200
    assert discovered.json()[0]["name"] == "test.echo"
    assert invoked.json() == {"echoed": "hello", "tenant": "tenant-a"}
    assert injected_identity.status_code == 422
    assert injected_identity.json()["error"]["code"] == "invalid_arguments"
