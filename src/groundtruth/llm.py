"""LLM clients exposing `.complete(system, user) -> str` (a JSON string).

- StubClient   : deterministic, offline, no API key. Builds a VALID selection
                 answer from the user payload so the demo runs end-to-end and
                 PASSES the gate with zero setup.
- AnthropicClient : real client wrapping the `anthropic` SDK (optional, lazy
                 import). Reads ANTHROPIC_API_KEY. Documented as optional.
"""

from __future__ import annotations

import json
import os
import re

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


class StubClient:
    """Offline, deterministic generator. No API key, no network.

    Given the user prompt JSON (which contains `candidates` and `allowed_facts`),
    it selects the top 1-2 candidates and emits an answer that, by construction,
    passes validate.validate_answer:
      - every why_matched cites a real source_fact_id from allowed_facts;
      - pricing.status = "not_calculated";
      - draft_offer.body_blocks contain only numbers present in the request or in
        allowed_facts (we copy fact text verbatim rather than synthesizing);
      - missing_for_offer: [];
      - quality.has_any_claim_without_source: false.
    """

    def complete(self, system: str, user: str) -> str:
        payload = json.loads(user)
        request = payload.get("request", "")
        candidates = payload.get("candidates", [])
        allowed_facts = payload.get("allowed_facts", [])

        facts_by_record: dict[str, list[dict]] = {}
        for f in allowed_facts:
            facts_by_record.setdefault(f["record_id"], []).append(f)

        selection = []
        body_blocks = []
        for cand in candidates[:2]:
            rid = cand["record_id"]
            facts = facts_by_record.get(rid, [])
            if not facts:
                continue
            why = [
                {
                    "claim": f["text"],
                    "source_url": f.get("source_url", cand.get("source_url", "")),
                    "source_fact_id": f["fact_id"],
                }
                for f in facts
            ]
            selection.append(
                {
                    "record_id": rid,
                    "confidence": cand.get("confidence", "medium"),
                    "why_matched": why,
                    "pricing": {"status": "not_calculated"},
                }
            )
            # Body text reuses fact strings verbatim, so any numbers they contain
            # are guaranteed to be in allowed_facts (the gate will accept them).
            title = cand.get("title", rid)
            body_blocks.append(
                {
                    "type": "item",
                    "text": f"Proposed: {title}.",
                }
            )
            body_blocks.append(
                {
                    "type": "boundary",
                    "text": "Price for a non-standard item is not calculated automatically.",
                }
            )

        if not selection:
            body_blocks = [
                {
                    "type": "intro",
                    "text": "No matching items were found in the catalog for this request.",
                }
            ]

        answer = {
            "selection": selection,
            "draft_offer": {"body_blocks": body_blocks},
            "missing_for_offer": [],
            "quality": {"has_any_claim_without_source": False},
        }
        return json.dumps(answer, ensure_ascii=False)


class AnthropicClient:
    """Real client wrapping the Anthropic SDK (optional dependency).

    Install with `pip install -r requirements-optional.txt` and set
    ANTHROPIC_API_KEY. The system prompt is sent as the `system` parameter (a
    good candidate for prompt caching in production), the user payload as a
    single user message.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 2048):
        import anthropic  # lazy / optional

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
