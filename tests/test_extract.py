"""Grounded extraction: the ingestion-side anti-hallucination gate.

The LLM proposes records; a deterministic check keeps only source_facts that
appear verbatim on the page. A record with no grounded facts is discarded.
"""

from __future__ import annotations

import json

from groundtruth.sources.extract import build_records, extract_records, is_grounded

PAGE = (
    "# NovaCore CR-630\n"
    "Cast-resin transformer, rated power 630 kVA.\n"
    "HV voltage class 10 kV, indoor installation.\n"
    "Price: on request."
)


def test_is_grounded_tolerates_whitespace_and_case_not_content():
    assert is_grounded("rated power 630 kVA", PAGE)
    assert is_grounded("RATED   POWER 630 kVA", PAGE)  # normalized match
    assert not is_grounded("voltage class 35 kV", PAGE)  # 35 never on page
    assert not is_grounded("", PAGE)


def test_build_records_drops_ungrounded_facts_and_reindexes():
    extracted = {
        "records": [
            {
                "title": "NovaCore CR-630",
                "product_family": "transformer",
                "product_type": "cast_resin",
                "config_mode": "custom_by_spec",
                "price_status": "request",
                "source_facts": [
                    {"text": "Cast-resin transformer, rated power 630 kVA."},
                    {"text": "voltage class 35 kV"},  # fabricated -> dropped
                    {"text": "HV voltage class 10 kV, indoor installation."},
                ],
            }
        ]
    }
    recs = build_records(extracted, PAGE, "https://shop.example/cr630")
    assert len(recs) == 1
    facts = recs[0].source_facts
    assert [f["fact_id"] for f in facts] == ["f1", "f2"]  # densely reindexed
    assert all(f["source_url"] == "https://shop.example/cr630" for f in facts)
    assert all("35 kV" not in f["text"] for f in facts)


def test_record_with_no_grounded_facts_is_discarded():
    extracted = {
        "records": [
            {"title": "Ghost", "source_facts": [{"text": "totally invented spec"}]}
        ]
    }
    assert build_records(extracted, PAGE, "u") == []


def test_price_amount_ignored_unless_status_fixed():
    extracted = {
        "records": [
            {
                "title": "NovaCore CR-630",
                "price_status": "request",
                "price_amount": 48000,  # must not survive: status is not "fixed"
                "source_facts": [
                    {"text": "Cast-resin transformer, rated power 630 kVA."}
                ],
            }
        ]
    }
    rec = build_records(extracted, PAGE, "u")[0]
    assert rec.price_amount is None


def test_invalid_enums_fall_back_to_safe_defaults():
    extracted = {
        "records": [
            {
                "title": "NovaCore CR-630",
                "config_mode": "garbage",
                "price_status": "made_up",
                "source_facts": [
                    {"text": "Cast-resin transformer, rated power 630 kVA."}
                ],
            }
        ]
    }
    rec = build_records(extracted, PAGE, "u")[0]
    assert rec.config_mode == "custom_by_spec"
    assert rec.price_status == "absent"


def test_extract_records_calls_client_and_grounds():
    class FakeLLM:
        def complete(self, system: str, user: str) -> str:
            assert "page_markdown" in user
            return json.dumps(
                {
                    "records": [
                        {
                            "title": "NovaCore CR-630",
                            "product_family": "transformer",
                            "product_type": "cast_resin",
                            "config_mode": "custom_by_spec",
                            "price_status": "request",
                            "source_facts": [
                                {
                                    "text": "Cast-resin transformer, rated power 630 kVA."
                                },
                                {"text": "this line is not on the page"},
                            ],
                        }
                    ]
                }
            )

    recs = extract_records(PAGE, "https://shop.example/cr630", FakeLLM())
    assert len(recs) == 1
    assert recs[0].product_family == "transformer"
    assert len(recs[0].source_facts) == 1  # ungrounded fact dropped
