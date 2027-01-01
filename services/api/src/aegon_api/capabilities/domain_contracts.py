"""Wire contracts for the built-in read-only capabilities."""

from decimal import Decimal
from typing import Annotated, Literal

from aegon_common.models import ContractModel
from pydantic import Field, StringConstraints

RecordId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
CentAmount = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]


class RecordInput(ContractModel):
    id: RecordId


class SearchInput(ContractModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    limit: Annotated[int, Field(strict=True, ge=1, le=20)] = 5


class PageInput(ContractModel):
    limit: Annotated[int, Field(strict=True, ge=1, le=20)] = 5
    offset: Annotated[int, Field(strict=True, ge=0, le=1000)] = 0


class AccountInput(ContractModel):
    pass


class Entry(ContractModel):
    id: RecordId
    title: Annotated[str, Field(min_length=1, max_length=256)]
    text: Annotated[str, Field(min_length=1, max_length=4000)]


class SearchResult(ContractModel):
    results: Annotated[tuple[Entry, ...], Field(max_length=20)]


class CitationResult(ContractModel):
    id: RecordId
    title: Annotated[str, Field(min_length=1, max_length=256)]
    quote: Annotated[str, Field(min_length=1, max_length=4000)]
    source_uri: Annotated[str, Field(min_length=1, max_length=2048)]
    locator: Annotated[str, Field(min_length=1, max_length=256)]


class ServiceStatus(ContractModel):
    id: RecordId
    state: Literal["operational", "degraded", "unavailable"]
    synthetic: Literal[True] = True


class LocationResult(ContractModel):
    id: RecordId
    covered: bool


class CompareInput(ContractModel):
    left_id: RecordId
    right_id: RecordId
    months: Annotated[int, Field(strict=True, ge=1, le=60)]


class PlanTotal(ContractModel):
    id: RecordId
    total: CentAmount


class Comparison(ContractModel):
    currency: Literal["USD"] = "USD"
    months: int
    left: PlanTotal
    right: PlanTotal


class SyntheticResult(ContractModel):
    synthetic: Literal[True]


class AccountSummary(SyntheticResult):
    display_name: str
    state: Literal["active", "closed"]


class Order(SyntheticResult):
    id: RecordId
    state: Literal["pending", "fulfilled"]
    total: CentAmount


class Orders(SyntheticResult):
    orders: Annotated[tuple[Order, ...], Field(max_length=20)]


class Billing(SyntheticResult):
    currency: Literal["USD"] = "USD"
    balance_due: CentAmount
