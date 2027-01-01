from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import pytest
from aegon_api.capabilities import (
    CapabilityContext,
    CapabilityInvocationError,
    CapabilityRegistry,
)
from aegon_api.capabilities.catalog import render_catalog
from aegon_api.capabilities.domain import build_domain_registry
from aegon_api.capabilities.fixtures import DEMO_TENANT, AccountData, PublicData
from aegon_common.models import ErrorCode
from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    payload: dict[str, JsonValue]
    expected: dict[str, JsonValue]
    invalid: dict[str, JsonValue]
    missing: dict[str, JsonValue] | None = None

    @property
    def account(self) -> bool:
        return self.name.startswith("account.")


CASES = (
    Case(
        "docs.search",
        {"query": "  CiTaTiOn GUIDE  ", "limit": 1},
        {
            "results": [
                {
                    "id": "citation-guide",
                    "title": "Citation guide",
                    "text": "Citations point to an approved evidence chunk and a source locator.",
                }
            ]
        },
        {"query": "   "},
        {"query": "no-match"},
    ),
    Case(
        "docs.get",
        {"id": "getting-started"},
        {"id": "getting-started", "title": "Getting started"},
        {"id": ""},
        {"id": "quick-tour"},
    ),
    Case(
        "content.search",
        {"query": "demo", "limit": 1},
        {
            "results": [
                {
                    "id": "release-notes",
                    "title": "Demo release notes",
                    "text": "This demo adds typed read-only tools.",
                }
            ]
        },
        {"query": "demo", "limit": 21},
        {"query": "no-match"},
    ),
    Case(
        "content.get",
        {"id": "quick-tour"},
        {"id": "quick-tour", "title": "Quick tour"},
        {"id": "a" * 65},
        {"id": "getting-started"},
    ),
    Case(
        "citation.open",
        {"id": "citation-guide"},
        {
            "locator": "section:citation-guide",
            "source_uri": "https://docs.example.invalid/citation-guide",
        },
        {"id": "https://example.test"},
        {"id": "quick-tour"},
    ),
    Case(
        "status.check",
        {"id": "demo-api"},
        {"state": "operational", "synthetic": True},
        {"id": False},
        {"id": "unknown"},
    ),
    Case(
        "location.validate",
        {"id": "demo-south"},
        {"covered": False},
        {"id": "demo south"},
        {"id": "unknown"},
    ),
    Case(
        "plan.compare",
        {"left_id": "starter", "right_id": "standard", "months": 2},
        {
            "currency": "USD",
            "left": {"id": "starter", "total": "19.99"},
            "right": {"id": "standard", "total": "42.47"},
        },
        {"left_id": "starter", "right_id": "standard", "months": 61},
        {"left_id": "starter", "right_id": "unknown", "months": 1},
    ),
    Case(
        "account.summary",
        {},
        {"display_name": "Synthetic Demo Account", "synthetic": True},
        {"tenant_id": "demo-tenant"},
    ),
    Case(
        "account.orders",
        {"limit": 1, "offset": 1},
        {
            "orders": [
                {"id": "demo-order-2", "state": "pending", "total": "4.75", "synthetic": True}
            ],
            "synthetic": True,
        },
        {"offset": -1},
    ),
    Case(
        "account.order",
        {"id": "demo-order-1"},
        {"id": "demo-order-1", "state": "fulfilled", "total": "12.50", "synthetic": True},
        {"id": ["demo-order-1"]},
        {"id": "unknown"},
    ),
    Case(
        "account.billing",
        {},
        {"currency": "USD", "balance_due": "4.75", "synthetic": True},
        {"user_id": "demo-user"},
    ),
)


def _context(*, account: bool, tenant: str = DEMO_TENANT) -> CapabilityContext:
    return CapabilityContext(
        tenant, frozenset({"account:read" if account else "tools:read"}), "session", "request"
    )


@pytest.fixture(scope="module")
def registry() -> CapabilityRegistry:
    return build_domain_registry()


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_tool_contract_and_scope(registry: CapabilityRegistry, case: Case) -> None:
    context = _context(account=case.account)
    result = asyncio.run(registry.invoke(case.name, case.payload, context))
    assert {key: result[key] for key in case.expected} == case.expected

    with pytest.raises(CapabilityInvocationError) as invalid:
        asyncio.run(registry.invoke(case.name, case.invalid, context))
    assert invalid.value.code is ErrorCode.INVALID_ARGUMENTS

    with pytest.raises(CapabilityInvocationError) as denied:
        asyncio.run(registry.invoke(case.name, case.payload, _context(account=not case.account)))
    assert denied.value.code is ErrorCode.UNAUTHORIZED

    if case.missing is not None:
        with pytest.raises(CapabilityInvocationError) as unknown:
            asyncio.run(registry.invoke(case.name, case.missing, context))
        assert unknown.value.code is ErrorCode.NOT_FOUND
    if case.account:
        with pytest.raises(CapabilityInvocationError) as other_tenant:
            asyncio.run(
                registry.invoke(case.name, case.payload, _context(account=True, tenant="other"))
            )
        assert other_tenant.value.code is ErrorCode.NOT_FOUND


def test_plan_rounds_half_up_and_returns_fixed_cent_strings(registry: CapabilityRegistry) -> None:
    result = asyncio.run(
        registry.invoke(
            "plan.compare",
            {"left_id": "starter", "right_id": "standard", "months": 1},
            _context(account=False),
        )
    )
    assert result["left"] == {"id": "starter", "total": "10.00"}
    assert result["right"] == {"id": "standard", "total": "22.49"}


def test_empty_order_page_retains_synthetic_label(registry: CapabilityRegistry) -> None:
    result = asyncio.run(
        registry.invoke("account.orders", {"offset": 1000}, _context(account=True))
    )
    assert result == {"orders": [], "synthetic": True}


def test_every_tool_times_out_with_slow_client() -> None:
    class SlowClient:
        async def public_data(self) -> PublicData:
            await asyncio.Future[None]()
            raise AssertionError("timeout did not cancel public lookup")

        async def account_data(self, tenant_id: str) -> AccountData | None:
            await asyncio.Future[None]()
            raise AssertionError("timeout did not cancel account lookup")

    slow_registry = build_domain_registry(SlowClient())

    async def check(case: Case) -> None:
        with pytest.raises(CapabilityInvocationError) as timed_out:
            await slow_registry.invoke(case.name, case.payload, _context(account=case.account))
        assert timed_out.value.code is ErrorCode.TIMEOUT
        assert timed_out.value.retryable

    async def run() -> None:
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            for case in CASES:
                group.create_task(check(case))

    asyncio.run(run())


def test_catalog_matches_default_registry(registry: CapabilityRegistry) -> None:
    schemas = registry.schemas()
    assert {schema.name for schema in schemas} == {case.name for case in CASES}
    assert all(schema.parallel_safe and schema.side_effect == "read" for schema in schemas)
    assert Path("docs/tools/catalog.md").read_text(encoding="utf-8") == render_catalog()
