"""End-to-end: a record ingested from a live page (a NON-energy domain, to prove
the schema is domain-neutral) flows through index -> retrieve -> generate -> the
anti-hallucination gate without touching the pipeline.
"""

from __future__ import annotations

from groundtruth import index as idx
from groundtruth.generate import generate_selection
from groundtruth.llm import StubClient
from groundtruth.retrieve import retrieve
from groundtruth.schema import record_to_dict
from groundtruth.sources.extract import build_records
from groundtruth.validate import validate_answer

PAGE = "# UltraBook X1\nUltrabook X1, 16 GB RAM, 1 TB SSD.\nPrice: on request."
EXTRACTED = {
    "records": [
        {
            "title": "UltraBook X1",
            "product_family": "laptop",
            "product_type": "ultrabook",
            "config_mode": "custom_by_spec",
            "price_status": "request",
            "source_facts": [
                {"text": "Ultrabook X1, 16 GB RAM, 1 TB SSD."},
                {"text": "Price: on request."},
            ],
        }
    ]
}


def test_ingested_nonenergy_record_passes_gate():
    recs = build_records(EXTRACTED, PAGE, "https://shop.example/x1")
    assert recs and recs[0].product_family == "laptop"

    records = {r.record_id: record_to_dict(r) for r in recs}
    chunks_objs = idx.build_chunks(recs)
    matrix = idx.embed_chunks(chunks_objs)
    chunks = [c.__dict__ for c in chunks_objs]

    query = "ultrabook with 16 GB RAM"
    candidates = retrieve(query, chunks, matrix)
    answer = generate_selection(query, candidates, records, client=StubClient())

    # The gate must not raise on live-ingested, grounded data.
    validate_answer(answer, records, request={"raw": query})
    assert answer["selection"], "expected the ingested laptop to be selected"
