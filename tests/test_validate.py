"""The showcase: the deterministic anti-hallucination gate."""

import pytest

from groundtruth.validate import ValidationError, validate_answer

RECORDS = {
    "demo:packaged-substation": {
        "config_mode": "custom_by_spec",
        "source_facts": [
            {
                "fact_id": "f1",
                "text": "Packaged substation, voltage classes 6 to 35 kV",
                "source_url": "u",
            },
            {"fact_id": "f2", "text": "Configured to specification", "source_url": "u"},
        ],
    },
}


def _answer(**over):
    base = {
        "selection": [
            {
                "record_id": "demo:packaged-substation",
                "confidence": "medium",
                "why_matched": [
                    {
                        "claim": "packaged substation",
                        "source_url": "u",
                        "source_fact_id": "f1",
                    }
                ],
                "pricing": {"status": "not_calculated"},
            }
        ],
        "draft_offer": {
            "body_blocks": [
                {"type": "intro", "text": "Packaged substation per request"}
            ]
        },
        "quality": {"has_any_claim_without_source": False},
    }
    base.update(over)
    return base


def test_valid_answer_passes():
    validate_answer(_answer(), RECORDS, request={"raw": "packaged substation 2x630"})


def test_rejects_unknown_record_id():
    bad = _answer(
        selection=[
            {
                "record_id": "demo:GHOST",
                "confidence": "low",
                "why_matched": [],
                "pricing": {"status": "not_calculated"},
            }
        ]
    )
    with pytest.raises(ValidationError):
        validate_answer(bad, RECORDS, request={"raw": "x"})


def test_rejects_fixed_price_for_custom():
    bad = _answer(
        selection=[
            {
                "record_id": "demo:packaged-substation",
                "confidence": "medium",
                "why_matched": [
                    {"claim": "x", "source_url": "u", "source_fact_id": "f1"}
                ],
                "pricing": {"status": "fixed"},
            }
        ]
    )
    with pytest.raises(ValidationError):
        validate_answer(bad, RECORDS, request={"raw": "x"})


def test_rejects_unbacked_source_fact():
    bad = _answer(
        selection=[
            {
                "record_id": "demo:packaged-substation",
                "confidence": "medium",
                "why_matched": [
                    {"claim": "x", "source_url": "u", "source_fact_id": "GHOST"}
                ],
                "pricing": {"status": "not_calculated"},
            }
        ]
    )
    with pytest.raises(ValidationError):
        validate_answer(bad, RECORDS, request={"raw": "x"})


def test_empty_selection_is_valid():
    # an empty selection is the honest "not found" answer; it must pass
    ans = _answer(
        selection=[],
        draft_offer={
            "body_blocks": [{"type": "intro", "text": "No matching items found"}]
        },
    )
    validate_answer(ans, RECORDS, request={"raw": "x"})


def test_catalog_backed_number_passes_request_number_only_would_reject():
    # 6 and 35 are not in the request but appear in the record's source_facts -> allowed
    ans = _answer(
        draft_offer={
            "body_blocks": [
                {"type": "intro", "text": "Substation 6 to 35 kV per request"}
            ]
        }
    )
    validate_answer(ans, RECORDS, request={"raw": "need a substation"})


def test_fabricated_number_in_draft_rejected():
    ans = _answer(
        draft_offer={
            "body_blocks": [{"type": "intro", "text": "Total cost 999000 USD"}]
        }
    )
    with pytest.raises(ValidationError):
        validate_answer(ans, RECORDS, request={"raw": "need a substation"})


def test_missing_quality_flag_fails_safe_not_crash():
    # the LLM omitted quality.has_any_claim_without_source -> reject, not KeyError
    ans = _answer(quality={})
    with pytest.raises(ValidationError, match="has_any_claim_without_source"):
        validate_answer(ans, RECORDS, request={"raw": "packaged substation"})


def test_missing_quality_block_fails_safe():
    ans = _answer()
    del ans["quality"]
    with pytest.raises(ValidationError, match="has_any_claim_without_source"):
        validate_answer(ans, RECORDS, request={"raw": "packaged substation"})


def test_block_without_text_key_does_not_crash():
    # a block may have no "text" key (e.g. a list) — the gate must not crash
    ans = _answer(
        draft_offer={
            "body_blocks": [{"type": "bullets", "items": ["substation per request"]}]
        }
    )
    validate_answer(ans, RECORDS, request={"raw": "substation"})


def test_unbacked_number_in_nested_block_field_rejected():
    # a fabricated number hidden in items, not text — still caught
    ans = _answer(
        draft_offer={
            "body_blocks": [{"type": "bullets", "items": ["Price 999000 USD"]}]
        }
    )
    with pytest.raises(ValidationError, match="999000"):
        validate_answer(ans, RECORDS, request={"raw": "substation"})


def test_rejects_claim_without_source_flag_true():
    bad = _answer(quality={"has_any_claim_without_source": True})
    with pytest.raises(ValidationError):
        validate_answer(bad, RECORDS, request={"raw": "x"})
