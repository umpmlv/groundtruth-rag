"""`python -m groundtruth.demo` — runs the full pipeline offline, no API key.

Loads examples/catalog.jsonl, builds an in-memory index with the zero-setup
hashing encoder, runs a few hardcoded queries through
retrieve -> generate (StubClient) -> validate -> render, writes demo/index.html,
and prints each case to stdout.
"""

from __future__ import annotations

import json
from pathlib import Path

from groundtruth import index as idx
from groundtruth import required_input as req
from groundtruth.generate import generate_selection
from groundtruth.llm import StubClient
from groundtruth.query import extract_query
from groundtruth.render import write_demo
from groundtruth.retrieve import retrieve
from groundtruth.schema import record_from_dict
from groundtruth.validate import validate_answer

_ROOT = Path(__file__).resolve().parents[2]
CATALOG = _ROOT / "examples" / "catalog.jsonl"
DEMO_OUT = _ROOT / "demo" / "index.html"

DEMO_QUERIES = [
    (1, "standard", "Cast-resin transformer 630 kVA 10 kV"),
    (2, "custom", "Packaged substation 2x630 kVA outdoor with ATS"),
    (3, "hard", "Main switchboard with ATS for an industrial site, 0.4 kV"),
]


def load_records(path: Path) -> dict:
    records: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        records[rec["record_id"]] = rec
    return records


def compute_stats(records: dict) -> dict:
    recs = list(records.values())
    cats = {r["category_path"][0] for r in recs if r.get("category_path")}
    cards = sum(1 for r in recs if r.get("source_kind") == "product_card")
    fixed = sum(1 for r in recs if r.get("price_status") == "fixed")
    pct = round(100 * fixed / len(recs)) if recs else 0
    return {
        "categories": len(cats),
        "cards": cards,
        "tables": sum(1 for r in recs if r.get("source_kind") == "subcategory_page"),
        "fixed_price_pct": pct,
    }


def _enrich_selection(answer: dict, records: dict) -> dict:
    for item in answer.get("selection", []):
        rid = item.get("record_id", "")
        rec = records.get(rid, {})
        item["title"] = rec.get("title", rid)
        item["source_url"] = rec.get("source_url", "")
    return answer


def apply_required_input(answer: dict, query_text: str, records: dict) -> dict:
    """Overwrite missing_for_offer with the DETERMINISTIC list from hand-authored
    templates (not LLM output). Use the family/mode of the first selected item,
    subtract what was extracted from the request and confirmed by the catalog."""
    selection = answer.get("selection", [])
    if not selection:
        return answer
    rec = records.get(selection[0].get("record_id", ""), {})
    if not rec:
        return answer
    extracted = set(extract_query(query_text)["attrs"]) - {
        "product_family",
        "product_type",
    }
    confirmed = set(rec.get("attrs", {}))
    missing_keys = req.missing_for_offer(
        product_family=rec.get("product_family", ""),
        product_type=rec.get("product_type", ""),
        config_mode=rec.get("config_mode", ""),
        extracted=extracted,
        confirmed_by_catalog=confirmed,
    )
    answer["missing_for_offer"] = [req.label(k) for k in missing_keys]
    return answer


def run(client=None) -> list[dict]:
    client = client or StubClient()
    records = load_records(CATALOG)
    record_objs = [record_from_dict(r) for r in records.values()]
    chunks_objs = idx.build_chunks(record_objs)
    matrix = idx.embed_chunks(chunks_objs)  # hashing encoder (no model download)
    chunks = [c.__dict__ for c in chunks_objs]
    stats = compute_stats(records)

    cases = []
    for order, kind, q in DEMO_QUERIES:
        candidates = retrieve(q, chunks, matrix)
        answer = generate_selection(q, candidates, records, client=client)
        validate_answer(answer, records, request={"raw": q})  # the gate
        answer = _enrich_selection(answer, records)
        answer = apply_required_input(answer, q, records)
        cases.append({"order": order, "kind": kind, "request": q, "answer": answer})

    write_demo(cases, stats, DEMO_OUT)
    return cases


def _print_case(case: dict) -> None:
    ans = case["answer"]
    print(f"\n=== Case {case['order']} ({case['kind']}) ===")
    print(f"  query   : {case['request']}")
    if ans["selection"]:
        for item in ans["selection"]:
            print(
                f"  selected: {item.get('title', item['record_id'])} "
                f"[{item.get('confidence', '?')}] -> {item.get('source_url', '')}"
            )
    else:
        print("  selected: (none — honest 'no match', gate-valid)")
    missing = ans.get("missing_for_offer", [])
    print(f"  missing_for_offer: {missing if missing else '(none)'}")


def main() -> None:
    cases = run()
    for case in cases:
        _print_case(case)
    print(f"\nWrote demo page -> {DEMO_OUT}")
    print("All cases passed the anti-hallucination gate.")


if __name__ == "__main__":
    main()
