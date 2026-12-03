"""Typed capability registration and invocation boundary."""

from aegon_api.capabilities.registry import (
    Capability,
    CapabilityContext,
    CapabilityInvocationError,
    CapabilityRegistry,
    CapabilitySchema,
    SideEffect,
    capability,
)

__all__ = [
    "Capability",
    "CapabilityContext",
    "CapabilityInvocationError",
    "CapabilityRegistry",
    "CapabilitySchema",
    "SideEffect",
    "capability",
]
