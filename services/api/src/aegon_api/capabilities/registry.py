"""Versioned, authorized, and validated capability invocation."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from types import MappingProxyType
from typing import Annotated, cast

from aegon_common.models import ContractModel, ErrorCode
from pydantic import BaseModel, Field, JsonValue, ValidationError

logger = logging.getLogger(__name__)

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")
_VERSION_PATTERN = re.compile(r"^[1-9][0-9]*\.[0-9]+\.[0-9]+$")
_IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_RESERVED_INPUT_FIELDS = frozenset({"identity", "scopes", "session_id", "tenant_id", "user_id"})

type CapabilityHandler[InputT: BaseModel, OutputT: BaseModel] = Callable[
    ["CapabilityContext", InputT], Awaitable[OutputT]
]


def _reserved_input_fields(input_model: type[BaseModel]) -> frozenset[str]:
    found: set[str] = set()

    def visit(node: JsonValue) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                found.update(_RESERVED_INPUT_FIELDS & properties.keys())
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(cast(JsonValue, input_model.model_json_schema(by_alias=True)))
    return frozenset(found)


class SideEffect(StrEnum):
    """Declared effect category used to enforce invocation policy."""

    NONE = "none"
    READ = "read"
    WRITE = "write"


@dataclass(frozen=True, slots=True)
class CapabilityContext:
    """Identity and authorization values established by the server."""

    tenant_id: str
    scopes: frozenset[str]
    session_id: str
    request_id: str

    def __post_init__(self) -> None:
        values = (self.tenant_id, self.session_id, self.request_id, *self.scopes)
        if not self.scopes or any(not value or len(value) > 128 for value in values):
            raise ValueError("capability context values must be non-empty and bounded")


class CapabilitySchema(ContractModel):
    """Public discovery document for one registered capability."""

    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")]
    version: Annotated[str, Field(pattern=r"^[1-9][0-9]*\.[0-9]+\.[0-9]+$")]
    scopes: tuple[Annotated[str, Field(min_length=1, max_length=128)], ...]
    timeout_s: Annotated[float, Field(gt=0, le=300)]
    side_effect: SideEffect
    parallel_safe: bool = False
    input_schema: dict[str, JsonValue]
    output_schema: dict[str, JsonValue]


class CapabilityInvocationError(Exception):
    """Stable failure returned by every capability transport."""

    def __init__(self, code: ErrorCode, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class Capability(ABC):
    """Type-erased registered capability with Pydantic validation hooks."""

    def __init__(
        self,
        *,
        name: str,
        version: str,
        scopes: tuple[str, ...],
        timeout_s: float,
        side_effect: SideEffect,
        input_model: type[BaseModel],
        output_model: type[BaseModel],
        parallel_safe: bool = False,
    ) -> None:
        if not _NAME_PATTERN.fullmatch(name):
            raise ValueError("capability name must be a lowercase dotted identifier")
        if not _VERSION_PATTERN.fullmatch(version):
            raise ValueError("capability version must use major.minor.patch")
        if not scopes or len(scopes) != len(set(scopes)):
            raise ValueError("capability scopes must be non-empty and unique")
        if any(not scope or len(scope) > 128 for scope in scopes):
            raise ValueError("capability scopes must be non-empty and bounded")
        if timeout_s <= 0 or timeout_s > 300:
            raise ValueError("capability timeout must be between 0 and 300 seconds")
        reserved = _reserved_input_fields(input_model)
        if reserved:
            fields = ", ".join(sorted(reserved))
            raise ValueError(f"capability input cannot declare server-owned fields: {fields}")
        self.name = name
        self.version = version
        self.scopes = scopes
        self.timeout_s = timeout_s
        self.side_effect = side_effect
        self.parallel_safe = parallel_safe
        self.input_model = input_model
        self.output_model = output_model

    def schema(self) -> CapabilitySchema:
        """Return the stable discovery contract without implementation details."""

        return CapabilitySchema(
            name=self.name,
            version=self.version,
            scopes=self.scopes,
            timeout_s=self.timeout_s,
            side_effect=self.side_effect,
            parallel_safe=self.parallel_safe,
            input_schema=cast(dict[str, JsonValue], self.input_model.model_json_schema()),
            output_schema=cast(dict[str, JsonValue], self.output_model.model_json_schema()),
        )

    def validate_input(self, payload: object) -> BaseModel:
        """Validate untrusted transport input against the declared contract."""

        return self.input_model.model_validate(payload)

    def validate_output(self, output: object) -> BaseModel:
        """Validate handler output before it crosses a transport boundary."""

        return self.output_model.model_validate(output)

    @abstractmethod
    async def call(self, context: CapabilityContext, arguments: BaseModel) -> object:
        """Invoke the typed implementation."""


class _TypedCapability[InputT: BaseModel, OutputT: BaseModel](Capability):
    def __init__(
        self,
        *,
        handler: CapabilityHandler[InputT, OutputT],
        name: str,
        version: str,
        scopes: tuple[str, ...],
        timeout_s: float,
        side_effect: SideEffect,
        input_model: type[InputT],
        output_model: type[OutputT],
        parallel_safe: bool,
    ) -> None:
        super().__init__(
            name=name,
            version=version,
            scopes=scopes,
            timeout_s=timeout_s,
            side_effect=side_effect,
            input_model=input_model,
            output_model=output_model,
            parallel_safe=parallel_safe,
        )
        self._handler = handler
        self._typed_input = input_model

    async def call(self, context: CapabilityContext, arguments: BaseModel) -> object:
        return await self._handler(context, self._typed_input.model_validate(arguments))


def capability[InputT: BaseModel, OutputT: BaseModel](
    *,
    name: str,
    version: str,
    scopes: tuple[str, ...],
    timeout_s: float,
    side_effect: SideEffect,
    input: type[InputT],
    output: type[OutputT],
    parallel_safe: bool = False,
) -> Callable[[CapabilityHandler[InputT, OutputT]], Capability]:
    """Decorate an async implementation with its versioned public contract."""

    def decorate(handler: CapabilityHandler[InputT, OutputT]) -> Capability:
        if not inspect.iscoroutinefunction(handler):
            raise TypeError("capability handlers must be async")
        return _TypedCapability(
            handler=handler,
            name=name,
            version=version,
            scopes=scopes,
            timeout_s=timeout_s,
            side_effect=side_effect,
            input_model=input,
            output_model=output,
            parallel_safe=parallel_safe,
        )

    return decorate


class CapabilityRegistry:
    """Concurrency-safe registry that becomes immutable before serving traffic."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._capabilities: Mapping[str, Capability] = {}
        self._frozen = False

    def register(self, registered: Capability) -> None:
        """Register one capability during application construction."""

        with self._lock:
            if self._frozen:
                raise RuntimeError("capability registry is frozen")
            if registered.name in self._capabilities:
                raise ValueError(f"capability already registered: {registered.name}")
            capabilities = dict(self._capabilities)
            capabilities[registered.name] = registered
            self._capabilities = capabilities

    def freeze(self) -> None:
        """Make the registry immutable and safe to share between transports."""

        with self._lock:
            if not self._frozen:
                self._capabilities = MappingProxyType(dict(self._capabilities))
                self._frozen = True

    def schemas(self) -> tuple[CapabilitySchema, ...]:
        """Return discovery schemas in deterministic name order."""

        self._require_frozen()
        return tuple(self._capabilities[name].schema() for name in sorted(self._capabilities))

    async def invoke(
        self,
        name: str,
        payload: object,
        context: CapabilityContext,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, JsonValue]:
        """Run the complete validation, authorization, and output boundary."""

        self._require_frozen()
        registered = self._capabilities.get(name)
        if registered is None:
            raise CapabilityInvocationError(ErrorCode.NOT_FOUND, "Capability was not found.")

        try:
            arguments = registered.validate_input(payload)
        except ValidationError as exception:
            raise CapabilityInvocationError(
                ErrorCode.INVALID_ARGUMENTS,
                "Capability arguments failed validation.",
            ) from exception

        if not set(registered.scopes) <= context.scopes:
            raise CapabilityInvocationError(
                ErrorCode.UNAUTHORIZED,
                "Capability scope is not authorized.",
            )
        if registered.side_effect is SideEffect.WRITE and (
            idempotency_key is None or not _IDEMPOTENCY_KEY_PATTERN.fullmatch(idempotency_key)
        ):
            raise CapabilityInvocationError(
                ErrorCode.INVALID_ARGUMENTS,
                "A valid idempotency key is required for write capabilities.",
            )

        try:
            async with asyncio.timeout(registered.timeout_s):
                raw_output = await registered.call(context, arguments)
        except TimeoutError as exception:
            raise CapabilityInvocationError(
                ErrorCode.TIMEOUT,
                "Capability execution timed out.",
                retryable=True,
            ) from exception
        except CapabilityInvocationError:
            raise
        except Exception as exception:
            logger.error(
                "Capability execution failed",
                extra={
                    "capability_name": registered.name,
                    "exception_type": type(exception).__name__,
                },
            )
            raise CapabilityInvocationError(
                ErrorCode.INTERNAL_ERROR,
                "Capability execution failed.",
            ) from exception

        try:
            output = registered.validate_output(raw_output)
        except ValidationError as exception:
            logger.error(
                "Capability output validation failed",
                extra={"capability_name": registered.name},
            )
            raise CapabilityInvocationError(
                ErrorCode.INTERNAL_ERROR,
                "Capability returned an invalid response.",
            ) from exception
        return cast(dict[str, JsonValue], output.model_dump(mode="json"))

    def _require_frozen(self) -> None:
        if not self._frozen:
            raise RuntimeError("capability registry must be frozen before use")
