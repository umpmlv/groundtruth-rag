"""Record -> Chunk -> embeddings. Chunk carries tokens for the lexical layer.

Encoder choice (zero-setup default):
    The default encoder is a pure-numpy hashing encoder with NO heavy deps, so
    the demo runs in seconds with no model download and no GPU. For the demo's
    ~15 records this is fine: the hard family/type filter plus the lexical bonus
    carry retrieval, and the anti-hallucination GATE (validate.py) is completely
    independent of embedding quality.

    For production-grade semantic recall, pass `e5_encoder()` (lazy import of
    sentence-transformers) — see requirements-optional.txt and the README.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from groundtruth.schema import Chunk, Record

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_MODEL_NAME = "intfloat/multilingual-e5-small"
_HASH_DIM = 384


def _tokens(rec: Record) -> list[str]:
    base = f"{rec.title} {rec.product_type} {' '.join(rec.category_path)}".lower()
    toks = set(_TOKEN_RE.findall(base))
    toks.add(rec.product_type)
    return sorted(toks)


def build_chunks(records: list[Record]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for rec in records:
        kind = (
            "category_capability"
            if rec.source_kind == "subcategory_page"
            else "product_card"
        )
        attrs_index: dict = {"tokens": _tokens(rec)}
        if "hv_voltage_kv" in rec.attrs:
            attrs_index["voltage_class_kv"] = rec.attrs["hv_voltage_kv"]["values"]
        if "rated_power_kva" in rec.attrs:
            attrs_index["rated_power_kva"] = [rec.attrs["rated_power_kva"]["value"]]
        chunks.append(
            Chunk(
                chunk_id=f"{rec.record_id}#{kind}",
                record_id=rec.record_id,
                chunk_kind=kind,
                source_url=rec.source_url,
                title=rec.title,
                product_family=rec.product_family,
                product_type=rec.product_type,
                config_mode=rec.config_mode,
                attrs_index=attrs_index,
                text=rec.text_for_rag,
            )
        )
    return chunks


def _hash_token(token: str, dim: int) -> int:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % dim


def _hashing_encoder(texts: list[str], dim: int = _HASH_DIM) -> np.ndarray:
    """Deterministic bag-of-hashed-tokens encoder. Pure numpy, no model download.

    Tokenizes each text, includes unigrams and adjacent bigrams, hashes each into
    a fixed-dim float vector with a sign derived from a second hash (to reduce
    collision cancellation), then L2-normalizes.
    """
    mat = np.zeros((len(texts), dim), dtype="float32")
    for row, text in enumerate(texts):
        toks = _TOKEN_RE.findall(text.lower())
        grams = list(toks)
        grams += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            idx = _hash_token(g, dim)
            sign = 1.0 if _hash_token(g + "#sign", 2) == 0 else -1.0
            mat[row, idx] += sign
        norm = float(np.linalg.norm(mat[row]))
        if norm > 0:
            mat[row] /= norm
    return mat


def e5_encoder():
    """Factory for the higher-quality encoder (lazy import of sentence-transformers).

    Usage:
        from groundtruth.index import build_chunks, embed_chunks, e5_encoder
        matrix = embed_chunks(chunks, encoder=e5_encoder())
    Requires `pip install -r requirements-optional.txt`.
    """

    from sentence_transformers import SentenceTransformer  # lazy / optional

    model = SentenceTransformer(_MODEL_NAME)

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(
            model.encode(texts, normalize_embeddings=True), dtype="float32"
        )

    return encode


def embed_chunks(chunks: list[Chunk], encoder=None) -> np.ndarray:
    """Embed chunk passages. `encoder is None` -> the zero-setup hashing encoder."""
    if encoder is None:
        encoder = _hashing_encoder
    texts = [f"passage: {c.text}" for c in chunks]
    return encoder(texts)


def save_index(chunks: list[Chunk], matrix: np.ndarray, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "index.npy", matrix)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")


def load_index(out_dir: Path) -> tuple[list[dict], np.ndarray]:
    out_dir = Path(out_dir)
    matrix = np.load(out_dir / "index.npy")
    chunks = [
        json.loads(line)
        for line in (out_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return chunks, matrix
