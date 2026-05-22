"""Request text -> structured query. Rule-first (regex). No LLM here.

Extraction is deterministic on purpose: the family/type it produces drives the
hard filter in retrieve.py, and the numbers it produces become "allowed" inputs
for the gate. Keeping it rule-based keeps that contract auditable.

The regexes encode the (public, non-confidential) energy-equipment domain:
ratings in kVA, voltage classes in kV, and a small map of product-type codes.
Swap this module to retarget another domain.
"""

from __future__ import annotations

import re

# substring -> (family, type_code). Order matters: specific before generic.
_TYPE_MAP: list[tuple[str, str, str]] = [
    ("cast-resin transformer", "transformer", "cast_resin"),
    ("dry-type transformer", "transformer", "dry_type"),
    ("oil-immersed transformer", "transformer", "oil"),
    ("transformer", "transformer", "transformer"),
    ("compact substation", "substation", "compact"),
    ("packaged substation", "substation", "packaged"),
    ("unit substation", "substation", "unit"),
    ("substation", "substation", "substation"),
    ("current transformer", "current_transformer", "ct"),
    ("main switchboard", "switchgear", "main_board"),
    ("distribution board", "switchgear", "dist_board"),
    ("switchgear", "switchgear", "switchgear"),
    ("busbar", "busbar", "busbar"),
    ("busway", "busbar", "busbar"),
]

_COUNT_POWER_RE = re.compile(r"(\d+)\s*[x×*]\s*(\d+(?:[.,]\d+)?)\s*kVA", re.IGNORECASE)
_POWER_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*kVA", re.IGNORECASE)
_VOLTAGE_RE = re.compile(r"(\d+(?:[-/]\d+)*)\s*kV\b", re.IGNORECASE)


def classify_family_type(text: str, category_path: list[str]) -> tuple[str, str]:
    haystack = (text + " " + " ".join(category_path)).lower()
    for needle, family, type_code in _TYPE_MAP:
        if needle in haystack:
            return family, type_code
    return "unknown", "unknown"


def extract_query(text: str) -> dict:
    low = text.lower()
    family, type_code = classify_family_type(text, [])
    attrs: dict = {"product_family": family, "product_type": type_code}

    m = _COUNT_POWER_RE.search(text)
    if m:
        attrs["transformer_count"] = int(m.group(1))
        attrs["rated_power_kva_each"] = int(float(m.group(2).replace(",", ".")))
    else:
        p = _POWER_RE.search(text)
        if p:
            attrs["rated_power_kva"] = int(float(p.group(1).replace(",", ".")))

    v = _VOLTAGE_RE.search(text)
    if v:
        attrs["hv_voltage_kv"] = [int(x) for x in re.split(r"[-/]", v.group(1))]

    if "outdoor" in low:
        attrs["installation"] = "outdoor"
    elif "indoor" in low:
        attrs["installation"] = "indoor"
    if "ats" in low or "automatic transfer" in low:
        attrs["avr_required"] = True

    return {"raw": text, "attrs": attrs}
