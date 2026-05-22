"""`python -m groundtruth.ingest --url <page> --out <file.jsonl>`

Live ingestion CLI: fetch a page through Bright Data Web Unlocker, extract
grounded Record objects with an LLM, and append them to a JSONL catalog the rest
of the pipeline (index -> retrieve -> generate -> gate -> render) can consume.

Credentials (never passed on the command line):
    BRIGHTDATA_API_KEY   Bright Data API token        (required)
    BRIGHTDATA_ZONE      Web Unlocker zone            (default web_unlocker1)
    ANTHROPIC_API_KEY    for the extraction LLM        (required unless --stub)

Example:
    export BRIGHTDATA_API_KEY=...    ANTHROPIC_API_KEY=...
    python -m groundtruth.ingest --url https://example.com/catalog --out examples/live_catalog.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from groundtruth.schema import record_to_dict
from groundtruth.sources.brightdata import BrightDataClient
from groundtruth.sources.extract import extract_records

logger = logging.getLogger(__name__)


def ingest_url(url: str, out_path: Path, *, llm_client, source_prefix: str) -> int:
    """Fetch one page, extract grounded records, append them to `out_path`.

    Returns the number of records written. The page fetch is done with markdown
    output so the extractor reads clean text rather than raw HTML.
    """
    fetcher = BrightDataClient()
    page = fetcher.fetch(url, markdown=True)
    records = extract_records(page, url, llm_client, source_prefix=source_prefix)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(record_to_dict(rec), ensure_ascii=False) + "\n")
    return len(records)


def _build_llm_client(use_stub: bool):
    if use_stub:
        from groundtruth.llm import StubClient

        return StubClient()
    from groundtruth.llm import AnthropicClient

    return AnthropicClient()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live ingestion via Bright Data.")
    parser.add_argument("--url", required=True, help="catalog/product page URL")
    parser.add_argument(
        "--out",
        default="examples/live_catalog.jsonl",
        help="JSONL file to append records to",
    )
    parser.add_argument(
        "--prefix",
        default="live",
        help="record_id prefix for ingested records",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="use the offline StubClient instead of the real LLM (no extraction)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    client = _build_llm_client(args.stub)
    n = ingest_url(
        args.url, Path(args.out), llm_client=client, source_prefix=args.prefix
    )
    logger.info("Ingested %d grounded record(s) from %s -> %s", n, args.url, args.out)


if __name__ == "__main__":
    main()
