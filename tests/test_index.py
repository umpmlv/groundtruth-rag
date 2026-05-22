"""Index: chunk building, the default hashing encoder, and the numpy store."""

import numpy as np

from groundtruth.index import (
    _hashing_encoder,
    build_chunks,
    embed_chunks,
    load_index,
    save_index,
)
from groundtruth.schema import Record


def _rec(**kw):
    base = dict(
        record_id="r1",
        source_url="u",
        source_kind="product_card",
        category_path=[],
        title="Cast-resin transformer 630 kVA",
        product_family="transformer",
        product_type="cast_resin",
        config_mode="standard",
        price_status="request",
    )
    base.update(kw)
    return Record(**base)


def test_build_chunks_indexes_tokens():
    chunks = build_chunks(
        [
            _rec(
                title="Packaged substation outdoor",
                product_family="substation",
                product_type="packaged",
                config_mode="custom_by_spec",
                source_kind="subcategory_page",
            )
        ]
    )
    assert chunks[0].chunk_kind == "category_capability"
    assert "packaged" in chunks[0].attrs_index["tokens"]


def test_card_chunk_kind():
    chunks = build_chunks([_rec()])
    assert chunks[0].chunk_kind == "product_card"


def test_embed_uses_passage_prefix_and_returns_matrix():
    captured = []

    def fake_encoder(texts):
        captured.extend(texts)
        return np.ones((len(texts), 4), dtype="float32")

    chunks = build_chunks([_rec(text_for_rag="Cast-resin 630")])
    mat = embed_chunks(chunks, encoder=fake_encoder)
    assert mat.shape == (1, 4)
    assert captured[0].startswith("passage: ")


def test_hashing_encoder_is_deterministic_and_normalized():
    a = _hashing_encoder(["cast-resin transformer 630 kVA"])
    b = _hashing_encoder(["cast-resin transformer 630 kVA"])
    assert np.allclose(a, b)  # deterministic
    assert a.shape[1] == 384
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5  # L2-normalized


def test_default_encoder_is_hashing_no_heavy_deps():
    # embed_chunks with encoder=None must work with numpy only (no model download)
    chunks = build_chunks([_rec(text_for_rag="transformer 630 kVA")])
    mat = embed_chunks(chunks)
    assert mat.shape == (1, 384)


def test_save_and_load_roundtrip(tmp_path):
    chunks = build_chunks([_rec(text_for_rag="transformer 630")])
    mat = embed_chunks(chunks)
    save_index(chunks, mat, tmp_path)
    loaded_chunks, loaded_mat = load_index(tmp_path)
    assert loaded_chunks[0]["record_id"] == "r1"
    assert np.allclose(loaded_mat, mat)
