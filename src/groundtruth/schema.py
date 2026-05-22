"""Catalog data schema: Record (a catalog entry) and Chunk (an index unit).

These are intentionally generic. The example domain ships energy-equipment data
(transformers / substations / switchgear), but nothing here is domain-specific:
any structured catalog can be expressed as Records and indexed as Chunks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CONFIG_MODES = {"standard", "configurable", "custom_by_spec"}
PRICE_STATUSES = {"fixed", "request", "absent"}
SOURCE_KINDS = {"product_card", "subcategory_page", "summary_table"}
CHUNK_KINDS = {"product_card", "category_capability"}
# Illustrative only — NOT enforced. `product_family` is a free-form lowercase
# slug so any domain can be ingested (laptops, pumps, ...); these are just the
# families the bundled energy-equipment example happens to use.
PRODUCT_FAMILIES = {
    "transformer",
    "substation",
    "switchgear",
    "current_transformer",
    "busbar",
}


@dataclass
class Record:
    """One catalog entry, normalized into a domain-neutral shape.

    `source_facts` is the backbone of the anti-hallucination gate: every claim a
    generator makes must cite one of these fact ids, and every number that ends
    up in generated text must be present in one of these facts (or in the
    request). See validate.py.
    """

    record_id: str
    source_url: str
    source_kind: str
    category_path: list[str]
    title: str
    product_family: str
    product_type: str
    config_mode: str
    price_status: str
    price_amount: float | None = None
    price_currency: str = "USD"
    price_raw: str = ""
    availability_status: str = "unknown"
    availability_raw: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)
    ranges: dict[str, Any] = field(default_factory=dict)
    capabilities: list[Any] = field(default_factory=list)
    source_facts: list[dict[str, Any]] = field(default_factory=list)
    text_for_rag: str = ""
    warnings: list[Any] = field(default_factory=list)
    crawl: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.config_mode not in CONFIG_MODES:
            raise ValueError(f"config_mode={self.config_mode!r} not in {CONFIG_MODES}")
        if self.price_status not in PRICE_STATUSES:
            raise ValueError(
                f"price_status={self.price_status!r} not in {PRICE_STATUSES}"
            )

    @property
    def source_fact_ids(self) -> set[str]:
        return {f["fact_id"] for f in self.source_facts}


@dataclass
class Chunk:
    """An index unit derived from a Record. Carries lexical tokens and the
    attrs used by the hard family/type filter and the attribute scorer."""

    chunk_id: str
    record_id: str
    chunk_kind: str
    source_url: str
    title: str
    product_family: str
    product_type: str
    config_mode: str
    attrs_index: dict[str, Any] = field(default_factory=dict)
    text: str = ""


def record_to_dict(rec: Record) -> dict:
    return asdict(rec)


def record_from_dict(d: dict) -> Record:
    return Record(**d)
