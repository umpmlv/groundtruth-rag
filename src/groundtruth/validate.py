"""The deterministic anti-hallucination gate, run AFTER generation.

Every claim/number in generated output must trace to a source. Unbacked content
is rejected. This is the whole point of the pipeline.

Design principles (intentional — do not "fix" these on review):
  - The gate is fail-safe: when in doubt, raise ValidationError rather than pass.
  - An EMPTY selection is VALID: an honest "no matching items found" beats
    invented ones. That is part of anti-hallucination, not a degenerate case.
  - Numbers allowed in generated text = numbers from the request UNION numbers
    found in the source_facts of the cited records. Any other number in the
    draft is a fabrication -> error.
  - `has_any_claim_without_source` is checked as `is not False`: None / "True" /
    1 also raise (stricter than the spec — correct for a gate).
  - Missing required keys (selection / pricing / body_blocks) raise KeyError on
    purpose: fail-loud for the pipeline's own internal data. We do NOT pin the
    shape of a body_block: an LLM may return a block with no `text` (a list, a
    heading) — we scan ALL strings in the block for numbers, which is stricter.
  - Custom (non-standard) items never get an invented price: their pricing
    status must be "not_calculated" or "request".
"""

from __future__ import annotations

import re


class ValidationError(Exception):
    pass


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def _all_strings(value) -> list[str]:
    """Recursively collect every string from an arbitrary block structure."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _all_strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _all_strings(v)]
    return []


def validate_answer(answer: dict, records: dict, request: dict) -> None:
    allowed_numbers = _numbers(request.get("raw", ""))
    for item in answer["selection"]:
        rid = item["record_id"]
        if rid not in records:
            raise ValidationError(f"unknown record_id: {rid}")
        facts = records[rid].get("source_facts", [])
        valid_facts = {f["fact_id"] for f in facts}
        for f in facts:
            allowed_numbers |= _numbers(f.get("text", ""))
        for ev in item.get("why_matched", []):
            if ev["source_fact_id"] not in valid_facts:
                raise ValidationError(
                    f"source_fact_id {ev['source_fact_id']} not in {rid}"
                )
        if records[rid]["config_mode"] != "standard":
            if item["pricing"]["status"] not in {"not_calculated", "request"}:
                raise ValidationError(
                    f"custom record {rid} has price status {item['pricing']['status']}"
                )
    for block in answer["draft_offer"]["body_blocks"]:
        for s in _all_strings(block):
            for num in _numbers(s):
                if num not in allowed_numbers:
                    raise ValidationError(
                        f"unbacked number {num!r} in draft block: {s!r}"
                    )
    if answer.get("quality", {}).get("has_any_claim_without_source") is not False:
        raise ValidationError("has_any_claim_without_source must be False")
