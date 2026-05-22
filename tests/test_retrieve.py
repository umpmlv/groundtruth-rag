"""Hybrid retrieval: hard family/type filter, lexical bonus, attr scoring."""

import numpy as np

from groundtruth.retrieve import (
    attr_score,
    classify_confidence,
    lexical_score,
    mismatch_penalty,
    retrieve,
    type_compatible,
)


def test_lexical_score_rewards_type_code_match():
    idx_match = {"tokens": ["packaged", "substation"]}
    idx_miss = {"tokens": ["cast_resin", "transformer"]}
    s_match = lexical_score(
        {"product_type": "packaged"}, "packaged substation", idx_match
    )
    s_miss = lexical_score(
        {"product_type": "packaged"}, "packaged substation", idx_miss
    )
    assert s_match > s_miss
    assert s_match >= 0.5  # the type-code bonus actually fired


def test_attr_score_power_match():
    idx = {"product_type": "packaged", "rated_power_kva": [630]}
    s = attr_score({"product_type": "packaged", "rated_power_kva_each": 630}, idx)
    assert s > 0


def test_penalty_only_when_relaxed():
    q = {"product_family": "substation", "product_type": "packaged"}
    idx = {"product_family": "current_transformer", "product_type": "ct"}
    assert mismatch_penalty(q, idx, relaxed=False) == 0.0
    assert mismatch_penalty(q, idx, relaxed=True) > 0.0


def test_type_compatible_within_substations():
    assert type_compatible("packaged", "compact")
    assert type_compatible("packaged", "packaged")
    assert not type_compatible("packaged", "ct")


def test_classify_confidence():
    assert classify_confidence(True, True) == "high"
    assert classify_confidence(True, False) == "medium"
    assert classify_confidence(False, False) == "low"


def test_substation_query_does_not_match_current_transformer():
    chunks = [
        {
            "chunk_id": "c1",
            "record_id": "sub",
            "chunk_kind": "category_capability",
            "source_url": "u1",
            "title": "Packaged substation",
            "product_family": "substation",
            "product_type": "packaged",
            "config_mode": "custom_by_spec",
            "attrs_index": {"tokens": ["packaged", "substation"]},
            "text": "packaged substation",
        },
        {
            "chunk_id": "c2",
            "record_id": "ct",
            "chunk_kind": "product_card",
            "source_url": "u2",
            "title": "Current transformer",
            "product_family": "current_transformer",
            "product_type": "ct",
            "config_mode": "standard",
            "attrs_index": {"tokens": ["current", "transformer"]},
            "text": "current transformer",
        },
    ]
    matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32")

    def fake_q_encoder(texts):
        return np.array([[1, 0, 0, 0]], dtype="float32")

    result = retrieve(
        "Packaged substation 2x630 kVA with ATS",
        chunks,
        matrix,
        q_encoder=fake_q_encoder,
    )
    assert result[0]["record_id"] == "sub"
    assert all(r["record_id"] != "ct" for r in result)


def test_unknown_chunk_not_filtered_by_typed_query():
    chunks = [
        {
            "chunk_id": "c1",
            "record_id": "unk",
            "chunk_kind": "product_card",
            "source_url": "u",
            "title": "Something",
            "product_family": "unknown",
            "product_type": "unknown",
            "config_mode": "standard",
            "attrs_index": {"tokens": ["something"]},
            "text": "something",
        },
    ]
    matrix = np.array([[0, 0, 0, 1]], dtype="float32")
    result = retrieve(
        "Packaged substation 2x630 kVA",
        chunks,
        matrix,
        q_encoder=lambda t: np.array([[0, 0, 0, 1]], dtype="float32"),
    )
    assert any(r["record_id"] == "unk" for r in result)  # unknown kept as a candidate
