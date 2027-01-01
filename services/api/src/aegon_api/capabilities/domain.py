"""Register fixture-backed tools through the shared capability boundary."""

from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Protocol

from aegon_common.models import ErrorCode
from pydantic import BaseModel

from aegon_api.capabilities.domain_contracts import (
    AccountInput,
    AccountSummary,
    Billing,
    CitationResult,
    CompareInput,
    Comparison,
    Entry,
    LocationResult,
    Order,
    Orders,
    PageInput,
    PlanTotal,
    RecordInput,
    SearchInput,
    SearchResult,
    ServiceStatus,
)
from aegon_api.capabilities.fixtures import AccountData, FixtureClient, Plan, PublicData
from aegon_api.capabilities.registry import (
    CapabilityContext,
    CapabilityHandler,
    CapabilityInvocationError,
    CapabilityRegistry,
    SideEffect,
    capability,
)


class DomainClient(Protocol):
    """Concurrent-read data source; account results must be scoped to the given tenant."""

    async def public_data(self) -> PublicData: ...

    async def account_data(self, tenant_id: str) -> AccountData | None: ...


class _Identified(Protocol):
    @property
    def id(self) -> str: ...


def _find[RecordT: _Identified](records: Sequence[RecordT], record_id: str) -> RecordT:
    for record in records:
        if record.id == record_id:
            return record
    raise CapabilityInvocationError(ErrorCode.NOT_FOUND, "Record was not found.")


def _search(entries: tuple[Entry, ...], arguments: SearchInput) -> SearchResult:
    terms = arguments.query.casefold().split()
    matches = tuple(
        entry
        for entry in entries
        if all(term in f"{entry.title} {entry.text}".casefold() for term in terms)
    )
    if not matches:
        raise CapabilityInvocationError(ErrorCode.NOT_FOUND, "No matching entries were found.")
    return SearchResult(results=matches[: arguments.limit])


def _total(plan: Plan, months: int) -> PlanTotal:
    total = (plan.monthly * months + plan.setup).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return PlanTotal(id=plan.id, total=total)


def build_domain_registry(client: DomainClient | None = None) -> CapabilityRegistry:
    """Build the default REST registry, or inject a concurrent-read source."""
    source = client if client is not None else FixtureClient()
    registry = CapabilityRegistry()

    def register[InputT: BaseModel, OutputT: BaseModel](
        name: str,
        input_model: type[InputT],
        output_model: type[OutputT],
        *,
        scope: str = "tools:read",
    ) -> Callable[[CapabilityHandler[InputT, OutputT]], CapabilityHandler[InputT, OutputT]]:
        def decorate(
            handler: CapabilityHandler[InputT, OutputT],
        ) -> CapabilityHandler[InputT, OutputT]:
            registry.register(
                capability(
                    name=name,
                    version="1.0.0",
                    scopes=(scope,),
                    timeout_s=1,
                    side_effect=SideEffect.READ,
                    input=input_model,
                    output=output_model,
                    parallel_safe=True,
                )(handler)
            )
            return handler

        return decorate

    async def account(context: CapabilityContext) -> AccountData:
        result = await source.account_data(context.tenant_id)
        if result is None:
            raise CapabilityInvocationError(ErrorCode.NOT_FOUND, "Demo account was not found.")
        return result

    @register("docs.search", SearchInput, SearchResult)
    async def docs_search(_: CapabilityContext, arguments: SearchInput) -> SearchResult:
        return _search((await source.public_data()).docs, arguments)

    @register("docs.get", RecordInput, Entry)
    async def docs_get(_: CapabilityContext, arguments: RecordInput) -> Entry:
        return _find((await source.public_data()).docs, arguments.id)

    @register("content.search", SearchInput, SearchResult)
    async def content_search(_: CapabilityContext, arguments: SearchInput) -> SearchResult:
        return _search((await source.public_data()).content, arguments)

    @register("content.get", RecordInput, Entry)
    async def content_get(_: CapabilityContext, arguments: RecordInput) -> Entry:
        return _find((await source.public_data()).content, arguments.id)

    @register("citation.open", RecordInput, CitationResult)
    async def citation_open(_: CapabilityContext, arguments: RecordInput) -> CitationResult:
        return _find((await source.public_data()).citations, arguments.id)

    @register("status.check", RecordInput, ServiceStatus)
    async def status_check(_: CapabilityContext, arguments: RecordInput) -> ServiceStatus:
        return _find((await source.public_data()).statuses, arguments.id)

    @register("location.validate", RecordInput, LocationResult)
    async def location_validate(_: CapabilityContext, arguments: RecordInput) -> LocationResult:
        return _find((await source.public_data()).locations, arguments.id)

    @register("plan.compare", CompareInput, Comparison)
    async def plan_compare(_: CapabilityContext, arguments: CompareInput) -> Comparison:
        plans = (await source.public_data()).plans
        return Comparison(
            months=arguments.months,
            left=_total(_find(plans, arguments.left_id), arguments.months),
            right=_total(_find(plans, arguments.right_id), arguments.months),
        )

    @register("account.summary", AccountInput, AccountSummary, scope="account:read")
    async def account_summary(context: CapabilityContext, _: AccountInput) -> AccountSummary:
        return (await account(context)).summary

    @register("account.orders", PageInput, Orders, scope="account:read")
    async def account_orders(context: CapabilityContext, arguments: PageInput) -> Orders:
        orders = (await account(context)).orders
        return Orders(
            orders=orders[arguments.offset : arguments.offset + arguments.limit],
            synthetic=True,
        )

    @register("account.order", RecordInput, Order, scope="account:read")
    async def account_order(context: CapabilityContext, arguments: RecordInput) -> Order:
        return _find((await account(context)).orders, arguments.id)

    @register("account.billing", AccountInput, Billing, scope="account:read")
    async def account_billing(context: CapabilityContext, _: AccountInput) -> Billing:
        return (await account(context)).billing

    registry.freeze()
    return registry
