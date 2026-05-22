"""Generation: robust JSON extraction, allowed-facts construction, StubClient."""

import json

import pytest

from groundtruth.generate import (
    _extract_json,
    build_allowed_facts,
    generate_selection,
)
from groundtruth.llm import StubClient
from groundtruth.validate import validate_answer


def test_extract_json_pure():
    assert _extract_json('{"selection": []}') == {"selection": []}


def test_extract_json_fenced():
    raw = 'Here is the result:\n```json\n{"selection": [1, 2]}\n```\ndone'
    assert _extract_json(raw) == {"selection": [1, 2]}


def test_extract_json_with_prose_prefix():
    raw = 'I selected some items.\n{"selection": [], "quality": {"ok": true}}'
    assert _extract_json(raw) == {"selection": [], "quality": {"ok": True}}


def test_extract_json_bare_fence_without_lang():
    raw = '```\n{"a": 1}\n```'
    assert _extract_json(raw) == {"a": 1}


def test_extract_json_no_json_raises():
    with pytest.raises(ValueError, match="no JSON object"):
        _extract_json("sorry, nothing found")


def test_build_allowed_facts_only_from_candidates():
    records = {
        "r1": {"source_facts": [{"fact_id": "f1", "text": "x", "source_url": "u"}]},
        "r2": {"source_facts": [{"fact_id": "f9", "text": "y", "source_url": "u"}]},
    }
    facts = build_allowed_facts(["r1"], records)
    assert [f["fact_id"] for f in facts] == ["f1"]
    assert facts[0]["record_id"] == "r1"


def test_generate_selection_parses_model_json():
    payload = {
        "selection": [],
        "draft_offer": {"body_blocks": []},
        "quality": {"has_any_claim_without_source": False},
    }

    class FakeClient:
        def complete(self, system, user):
            return json.dumps(payload)

    out = generate_selection("request", candidates=[], records={}, client=FakeClient())
    assert out == payload


def test_generate_selection_tolerates_fenced_output():
    class FencedClient:
        def complete(self, system, user):
            return '```json\n{"selection": [], "quality": {}}\n```'

    candidates = [{"record_id": "r1"}]
    records = {"r1": {"source_facts": [{"fact_id": "f1", "text": "x"}]}}
    out = generate_selection("request", candidates, records, client=FencedClient())
    assert out == {"selection": [], "quality": {}}


def test_stub_client_produces_gate_valid_answer():
    records = {
        "demo:packaged-substation": {
            "config_mode": "custom_by_spec",
            "title": "Packaged substation",
            "source_url": "https://example.com/x",
            "source_facts": [
                {
                    "fact_id": "f1",
                    "text": "Packaged substation 6 to 35 kV",
                    "source_url": "https://example.com/x",
                },
            ],
        }
    }
    candidates = [
        {
            "record_id": "demo:packaged-substation",
            "title": "Packaged substation",
            "confidence": "medium",
            "source_url": "https://example.com/x",
        }
    ]
    answer = generate_selection(
        "packaged substation per spec", candidates, records, client=StubClient()
    )
    # the stub's output passes the deterministic gate by construction
    validate_answer(answer, records, request={"raw": "packaged substation per spec"})
    assert answer["selection"][0]["pricing"]["status"] == "not_calculated"
    assert answer["quality"]["has_any_claim_without_source"] is False


def test_stub_client_empty_when_no_facts():
    answer = generate_selection(
        "anything", candidates=[], records={}, client=StubClient()
    )
    assert answer["selection"] == []
    validate_answer(answer, {}, request={"raw": "anything"})
