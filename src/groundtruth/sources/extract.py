"""Fetched page (markdown) -> grounded Record objects.

Two stages, mirroring the downstream pipeline:

  1. The LLM PROPOSES structured product records from the page. This is the soft
     contract — the model is told to copy `source_facts` verbatim from the page.
  2. A DETERMINISTIC grounding check verifies that every `source_fact`'s text
     actually appears on the page. Facts that don't are dropped; a record left
     with no grounded facts is discarded.

This is the anti-hallucination gate applied at INGESTION: nothing enters the
catalog that isn't traceable to the live source. The downstream gate
(validate.py) then guarantees nothing fabricated reaches the customer either.
"""

from __future__ import annotations

import json
import re

from groundtruth.generate import _extract_json
from groundtruth.schema import CONFIG_MODES, PRICE_STATUSES, Record

EXTRACT_SYSTEM = """You extract product catalog entries from a web page given as markdown.
Return STRICTLY one JSON object: {"records": [...]}. Each record has:
- title: the product name exactly as it appears on the page.
- product_family / product_type: short lowercase slugs you infer from the page
  (e.g. "laptop"/"ultrabook", "pump"/"centrifugal"). Use "unknown" if unclear.
- category_path: list of breadcrumb strings if the page shows them, else [].
- config_mode: "standard" (off-the-shelf, fixed price), "configurable", or
  "custom_by_spec" (built/quoted to specification).
- price_status: "fixed" (a concrete price is shown), "request" (price on request),
  or "absent" (no price information at all).
- price_amount: the numeric price ONLY when price_status is "fixed"; else null.
- source_facts: a list of SHORT, VERBATIM text spans copied EXACTLY from the page
  (do NOT paraphrase, do NOT translate, do NOT invent). Each: {"text": "<span>"}.
  Every claim about the product must be backed by one of these spans.
Rules:
- Copy source_facts verbatim. If a detail is not literally on the page, omit it.
- NEVER invent a price. No price shown -> price_status "absent", price_amount null.
- If the page has no products, return {"records": []}.
JSON only: no markdown fence, no prose before or after."""


def _normalize(text: str) -> str:
    """Lowercase and collapse all whitespace runs to a single space."""
    return re.sub(r"\s+", " ", text).strip().lower()


def is_grounded(fact_text: str, page: str) -> bool:
    """A fact is grounded iff its normalized text is a substring of the normalized
    page. Whitespace/case differences are tolerated; content is not."""
    needle = _normalize(fact_text)
    if not needle:
        return False
    return needle in _normalize(page)


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "item"


def build_records(
    extracted: dict,
    page: str,
    source_url: str,
    *,
    source_prefix: str = "live",
) -> list[Record]:
    """Turn raw LLM extraction into grounded Record objects.

    Drops any source_fact not grounded in `page`; discards a record left with no
    grounded facts. fact_ids are reassigned densely (f1, f2, ...) over survivors.
    """
    records: list[Record] = []
    for i, raw in enumerate(extracted.get("records", [])):
        facts: list[dict] = []
        for raw_fact in raw.get("source_facts", []):
            text = (raw_fact.get("text") or "").strip()
            if is_grounded(text, page):
                facts.append(
                    {
                        "fact_id": f"f{len(facts) + 1}",
                        "text": text,
                        "source_url": source_url,
                    }
                )
        if not facts:
            continue

        title = (raw.get("title") or "").strip() or f"item {i + 1}"
        config_mode = raw.get("config_mode", "custom_by_spec")
        if config_mode not in CONFIG_MODES:
            config_mode = "custom_by_spec"
        price_status = raw.get("price_status", "absent")
        if price_status not in PRICE_STATUSES:
            price_status = "absent"
        price_amount = raw.get("price_amount") if price_status == "fixed" else None

        records.append(
            Record(
                record_id=f"{source_prefix}:{_slug(title)}-{i + 1}",
                source_url=source_url,
                source_kind="product_card",
                category_path=raw.get("category_path") or [],
                title=title,
                product_family=(raw.get("product_family") or "unknown").lower(),
                product_type=(raw.get("product_type") or "unknown").lower(),
                config_mode=config_mode,
                price_status=price_status,
                price_amount=price_amount,
                text_for_rag=f"{title}. " + " ".join(f["text"] for f in facts),
                source_facts=facts,
                crawl={"ingested_via": "brightdata", "source_url": source_url},
            )
        )
    return records


def extract_records(
    page: str,
    source_url: str,
    client,
    *,
    source_prefix: str = "live",
) -> list[Record]:
    """Full extraction: LLM proposes -> grounding check -> Record objects.

    `client` is any object exposing `.complete(system, user) -> str` (see
    groundtruth.llm). In tests it is mocked.
    """
    user = json.dumps(
        {"source_url": source_url, "page_markdown": page}, ensure_ascii=False
    )
    raw = client.complete(EXTRACT_SYSTEM, user)
    extracted = _extract_json(raw)
    return build_records(extracted, page, source_url, source_prefix=source_prefix)
