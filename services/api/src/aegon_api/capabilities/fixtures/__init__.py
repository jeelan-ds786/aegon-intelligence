"""SYNTHETIC DEMO FIXTURES ONLY. No customer records or live service status."""

from dataclasses import dataclass
from decimal import Decimal

from aegon_api.capabilities.domain_contracts import (
    AccountSummary,
    Billing,
    CitationResult,
    Entry,
    LocationResult,
    Order,
    ServiceStatus,
)


@dataclass(frozen=True, slots=True)
class Plan:
    id: str
    monthly: Decimal
    setup: Decimal


@dataclass(frozen=True, slots=True)
class PublicData:
    docs: tuple[Entry, ...]
    content: tuple[Entry, ...]
    statuses: tuple[ServiceStatus, ...]
    locations: tuple[LocationResult, ...]
    plans: tuple[Plan, ...]
    citations: tuple[CitationResult, ...]


@dataclass(frozen=True, slots=True)
class AccountData:
    summary: AccountSummary
    orders: tuple[Order, ...]
    billing: Billing


DEMO_TENANT = "demo-tenant"
_ACCOUNT = AccountData(
    summary=AccountSummary(display_name="Synthetic Demo Account", state="active", synthetic=True),
    orders=(
        Order(id="demo-order-1", state="fulfilled", total=Decimal("12.50"), synthetic=True),
        Order(id="demo-order-2", state="pending", total=Decimal("4.75"), synthetic=True),
    ),
    billing=Billing(balance_due=Decimal("4.75"), synthetic=True),
)
_DOCS = (
    Entry(
        id="getting-started",
        title="Getting started",
        text="Send a question and inspect the cited evidence before using the answer.",
    ),
    Entry(
        id="citation-guide",
        title="Citation guide",
        text="Citations point to an approved evidence chunk and a source locator.",
    ),
)
_PUBLIC = PublicData(
    docs=_DOCS,
    content=(
        Entry(
            id="release-notes",
            title="Demo release notes",
            text="This demo adds typed read-only tools.",
        ),
        Entry(
            id="quick-tour",
            title="Quick tour",
            text="Try searching for documentation in the tool catalog.",
        ),
    ),
    statuses=(ServiceStatus(id="demo-api", state="operational"),),
    locations=(
        LocationResult(id="demo-north", covered=True),
        LocationResult(id="demo-south", covered=False),
    ),
    plans=(
        Plan("starter", Decimal("9.995"), Decimal("0")),
        Plan("standard", Decimal("19.985"), Decimal("2.50")),
    ),
    citations=tuple(
        CitationResult(
            id=entry.id,
            title=entry.title,
            quote=entry.text,
            source_uri=f"https://docs.example.invalid/{entry.id}",
            locator=f"section:{entry.id}",
        )
        for entry in _DOCS
    ),
)


class FixtureClient:
    """Local, immutable data source; account lookup uses the authenticated tenant."""

    async def public_data(self) -> PublicData:
        return _PUBLIC

    async def account_data(self, tenant_id: str) -> AccountData | None:
        return _ACCOUNT if tenant_id == DEMO_TENANT else None
