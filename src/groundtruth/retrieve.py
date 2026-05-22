"""query -> scored chunks -> aggregate by record_id -> confidence.

Hybrid retrieval:
    1. rule-first extract (query.py) gives family/type/attrs.
    2. HARD filter by family/type when they are confidently extracted. If that
       leaves an empty pool we relax to all chunks and apply a mismatch penalty
       (so we still answer, but down-weight off-family results).
    3. score = W_VECTOR * cosine + W_LEXICAL * token-overlap + W_ATTR * attr-match
       - penalty (relaxed only).

The penalty is active ONLY in relax mode. Weights are defaults validated against
a hard case, not tuned to the demo queries.
"""

from __future__ import annotations

import numpy as np

from groundtruth.query import extract_query

W_VECTOR, W_LEXICAL, W_ATTR = 0.5, 0.2, 0.4

# weakly-compatible types (substations among themselves)
_COMPAT = {
    ("packaged", "compact"),
    ("compact", "packaged"),
    ("packaged", "unit"),
    ("unit", "packaged"),
    ("compact", "unit"),
    ("unit", "compact"),
}


def lexical_score(q_attrs: dict, query_text: str, attrs_index: dict) -> float:
    tokens = set(attrs_index.get("tokens", []))
    q_tokens = set(query_text.lower().split())
    overlap = len(q_tokens & tokens) / (len(q_tokens) or 1)
    bonus = 0.0
    qt = q_attrs.get("product_type")
    if qt and qt in tokens:
        bonus += 0.5
    return overlap + bonus


def attr_score(q_attrs: dict, idx: dict) -> float:
    score = 0.0
    if q_attrs.get("product_type") and q_attrs["product_type"] == idx.get(
        "product_type"
    ):
        score += 0.30
    power = q_attrs.get("rated_power_kva_each") or q_attrs.get("rated_power_kva")
    if power and power in idx.get("rated_power_kva", []):
        score += 0.25
    if q_attrs.get("hv_voltage_kv"):
        if set(q_attrs["hv_voltage_kv"]) & set(idx.get("voltage_class_kv", [])):
            score += 0.20
    return score


def mismatch_penalty(q_attrs: dict, idx: dict, *, relaxed: bool) -> float:
    if not relaxed:
        return 0.0
    penalty = 0.0
    if q_attrs.get("product_family") and idx.get("product_family"):
        if q_attrs["product_family"] != idx["product_family"]:
            penalty += 0.50
    return penalty


def type_compatible(qt: str, ct: str) -> bool:
    return qt == ct or (qt, ct) in _COMPAT


def classify_confidence(matched_type: bool, power_or_voltage_confirmed: bool) -> str:
    if matched_type and power_or_voltage_confirmed:
        return "high"
    if matched_type:
        return "medium"
    return "low"


def retrieve(
    query_text: str,
    chunks: list[dict],
    matrix: np.ndarray,
    q_encoder=None,
    top_k: int = 8,
) -> list[dict]:
    q = extract_query(query_text)
    qa = q["attrs"]

    # 1. hard filter by family/type, when they are explicitly extracted.
    # A chunk with unknown classification is NOT dropped — we don't know what it is.
    keep_idx = []
    for i, ch in enumerate(chunks):
        if (
            qa.get("product_family")
            and qa["product_family"] != "unknown"
            and ch["product_family"] != "unknown"
            and ch["product_family"] != qa["product_family"]
        ):
            continue
        if (
            qa.get("product_type")
            and qa["product_type"] != "unknown"
            and ch["product_type"] != "unknown"
            and not type_compatible(qa["product_type"], ch["product_type"])
        ):
            continue
        keep_idx.append(i)
    relaxed = not keep_idx
    if relaxed:
        keep_idx = list(range(len(chunks)))

    # 2. query vector
    if q_encoder is None:
        from groundtruth.index import _hashing_encoder

        q_encoder = _hashing_encoder
    qv = q_encoder([f"query: {query_text}"])[0]

    scored = []
    for i in keep_idx:
        ch = chunks[i]
        vec = float(np.dot(qv, matrix[i]))
        lex = lexical_score(qa, query_text, ch["attrs_index"])
        att = attr_score(qa, {**ch["attrs_index"], "product_type": ch["product_type"]})
        pen = mismatch_penalty(qa, ch, relaxed=relaxed)
        score = W_VECTOR * vec + W_LEXICAL * lex + W_ATTR * att - pen
        matched_type = qa.get("product_type") == ch["product_type"]
        conf = classify_confidence(matched_type, att >= 0.2)
        scored.append(
            {
                "record_id": ch["record_id"],
                "title": ch["title"],
                "source_url": ch["source_url"],
                "config_mode": ch["config_mode"],
                "score": round(score, 4),
                "confidence": conf,
            }
        )

    # 3. aggregate by record_id (several chunks -> one position, best score)
    best: dict[str, dict] = {}
    for s in scored:
        cur = best.get(s["record_id"])
        if cur is None or s["score"] > cur["score"]:
            best[s["record_id"]] = s
    conf_order = {"high": 2, "medium": 1, "low": 0}
    return sorted(
        best.values(),
        key=lambda s: (conf_order[s["confidence"]], s["score"]),
        reverse=True,
    )[:top_k]
