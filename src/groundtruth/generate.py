"""Retrieved candidates -> a selection JSON from the LLM. Contract: only allowed_facts.

`client` is any object exposing `.complete(system, user) -> str` returning JSON.
In tests it is mocked; in production it wraps an LLM SDK (see llm.py). The system
prompt is the soft contract; validate.py is the hard, deterministic gate.
"""

from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)

SYSTEM = """You select equipment for a request STRICTLY from the supplied catalog items.
This catalog is largely non-standard: most items are configured to spec, price on request.
Rules:
- Use ONLY items from allowed_facts. If nothing fits -> selection: [].
- Every claim carries a source_fact_id from the supplied set. Do not invent facts.
- NUMBERS in the offer text: only those present in the request or in allowed_facts.
  Do NOT add typical voltages/powers/dimensions/quantities that are absent from the
  sources (e.g. do not write "10-20-35 kV" when the facts only mention "630 kVA").
- Do NOT number lists ("1)", "2."): a list ordinal counts as an unrecoverable number.
  Enumerate with dashes or words.
- Pricing: for non-standard items (config_mode != standard) pricing.status = not_calculated.
  Never fabricate a numeric price.
- For non-standard items add a boundary block: "Price for a non-standard item is not
  calculated automatically."
Return EXACTLY one JSON object matching the schema. Required top-level keys:
- selection: [] (each element: record_id, confidence,
  why_matched[{claim, source_url, source_fact_id}], pricing{status});
- draft_offer: {body_blocks: [{type, text}]};
- missing_for_offer: [] (strings — what to clarify with the customer);
- quality: {has_any_claim_without_source: false} — set false ONLY if EVERY claim
  carries a source_fact_id; otherwise true.
JSON only: no markdown fence, no prose before or after."""


def _extract_json(raw: str) -> dict:
    """Pull a JSON object out of an LLM response: clean, fenced, or wrapped in prose.

    Real LLM outputs often wrap JSON in a markdown fence or prefix it with text, so
    a direct json.loads fails. Try the raw string, then a fence, then balance the
    first {...} object.
    """
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fenced = _FENCE_RE.search(raw)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start = raw.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"no JSON object in LLM response: {raw[:200]!r}")


def build_allowed_facts(record_ids: list[str], records: dict) -> list[dict]:
    facts = []
    for rid in record_ids:
        for f in records.get(rid, {}).get("source_facts", []):
            facts.append({"record_id": rid, **f})
    return facts


def generate_selection(
    query_text: str, candidates: list[dict], records: dict, client
) -> dict:
    allowed = build_allowed_facts([c["record_id"] for c in candidates], records)
    user = json.dumps(
        {"request": query_text, "candidates": candidates, "allowed_facts": allowed},
        ensure_ascii=False,
    )
    raw = client.complete(SYSTEM, user)
    return _extract_json(raw)
