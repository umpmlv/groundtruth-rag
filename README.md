# groundtruth-rag

[![CI](https://github.com/umpmlv/groundtruth-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/umpmlv/groundtruth-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

> Production RAG pipelines that don't hallucinate — every fact traces to a source.

![groundtruth-rag demo: requests resolved against a catalog, every selected item linked to its source, with a deterministic gate that rejects unbacked numbers](docs/demo-preview.png)

## The problem

Large language models are fluent and confident, which is exactly why they are
dangerous in a sales or engineering workflow: they will happily invent a price,
a voltage class, or a quantity that was never in your catalog. A human reading
the output cannot tell the invented numbers from the real ones, and an
enterprise cannot act on a quote it can't trust.

`groundtruth-rag` is a small, self-contained RAG pipeline built around a single
non-negotiable rule: **every claim and every number in the generated output must
trace back to a retrieved source, or it gets rejected.**

## How it works

```
request text
   │
   ▼  rule-first extraction (query.py)        family / type / numeric attrs
   ▼  hard family/type filter + relax fallback (retrieve.py)
   ▼  hybrid score = vector + lexical + attribute   → ranked candidates
   ▼  LLM produces a selection (generate.py + llm.py)
   ▼  ┌─────────────────────────────────────────────────────────────┐
      │  DETERMINISTIC ANTI-HALLUCINATION GATE  (validate.py)         │
      │  • every why_matched cites a real source_fact_id             │
      │  • every number in the draft is in the request or a fact     │
      │  • non-standard items never get an invented price            │
      │  • fail-safe: when in doubt, reject                          │
      └─────────────────────────────────────────────────────────────┘
   ▼  render (render.py) → demo/index.html
```

1. **Hybrid retrieval.** A rule-first extractor parses the request into a product
   family, type, and numeric attributes. A **hard filter** keeps only catalog
   chunks of a compatible family/type (with a relax fallback + mismatch penalty
   if that leaves nothing), then ranks the survivors by a hybrid score:
   `0.5·vector + 0.2·lexical + 0.4·attribute`.
2. **LLM selection.** The model is asked to pick items *only* from the supplied
   candidates and to attach a `source_fact_id` to every claim. This is the soft
   contract.
3. **The gate.** `validate.py` is the hard contract and the whole point of the
   repo. It re-derives the set of allowed numbers (request ∪ cited source facts)
   and rejects any draft number outside it; it rejects any claim citing an
   unknown fact id; it forbids a fixed price on a non-standard item; and it
   fails safe — an empty selection is *valid* (an honest "no match" beats a
   fabricated one), but a missing quality flag is an error, not a pass.

## The gate in action

A fabricated price never reaches the customer:

```python
from groundtruth.validate import validate_answer, ValidationError

records = {
    "demo:packaged-substation": {
        "config_mode": "custom_by_spec",
        "source_facts": [
            {"fact_id": "f1",
             "text": "Packaged substation, voltage classes 6 to 35 kV",
             "source_url": "https://example.com/x"},
        ],
    }
}

answer = {
    "selection": [{
        "record_id": "demo:packaged-substation",
        "confidence": "medium",
        "why_matched": [{"claim": "packaged substation",
                         "source_url": "https://example.com/x",
                         "source_fact_id": "f1"}],
        "pricing": {"status": "not_calculated"},
    }],
    # the model invented a price — 48000 appears in no source fact and no request
    "draft_offer": {"body_blocks": [{"type": "price", "text": "Estimated cost: 48000 USD"}]},
    "quality": {"has_any_claim_without_source": False},
}

validate_answer(answer, records, request={"raw": "need a packaged substation"})
# raises:
# ValidationError: unbacked number '48000' in draft block: 'Estimated cost: 48000 USD'
```

The same answer with the fabricated price removed (or replaced by a number that
actually appears in `f1`, e.g. "6 to 35 kV") passes.

## Quickstart

```bash
pip install -e .                     # installs the package + numpy
python -m groundtruth.demo           # offline, no API key, no model download
open demo/index.html                 # see the rendered output
pytest                               # 41 tests, ~0.1s
```

The demo loads `examples/catalog.jsonl`, builds an index with a lightweight
pure-numpy hashing encoder, runs three example requests through
retrieve → generate → **gate** → render, and writes `demo/index.html`. It runs
in a second with no GPU and no network.

## Optional: real embeddings and a real LLM

Everything above runs offline. Two upgrades are available via
`requirements-optional.txt`:

```bash
pip install -r requirements-optional.txt
```

- **Higher-quality embeddings.** The default encoder is a deterministic
  bag-of-hashed-tokens vector (no model download). For stronger semantic recall,
  pass the e5-small encoder:

  ```python
  from groundtruth.index import build_chunks, embed_chunks, e5_encoder
  matrix = embed_chunks(chunks, encoder=e5_encoder())
  ```

  Quality on the 15-record demo is fine with hashing because the hard
  family/type filter and the lexical bonus carry retrieval — and the gate is
  independent of embedding quality.

- **A real LLM.** `groundtruth.llm.AnthropicClient` wraps the Anthropic SDK
  (reads `ANTHROPIC_API_KEY`). Swap it in for the default offline `StubClient`:

  ```python
  from groundtruth.demo import run
  from groundtruth.llm import AnthropicClient
  run(client=AnthropicClient())
  ```

  The gate runs identically regardless of which client produced the answer.

## Ingestion is pluggable

The offline demo ships **pre-structured synthetic data** (`examples/catalog.jsonl`).
In production, the ingestion layer can be any scraper, ETL job, or web-data API:
its only job is to emit `groundtruth.schema.Record` objects. Retrieval,
generation, and the gate are all downstream of that schema and do not care where
the records came from — `product_family` is a free-form slug, so the same
pipeline ingests laptops or pumps as readily as transformers.

## Live ingestion: Bright Data + a grounded extractor

`groundtruth.sources` ships a real ingestion adapter that pulls **live web pages**
into the catalog and grounds every fact in them:

```bash
export BRIGHTDATA_API_KEY=...      # Bright Data API token
export BRIGHTDATA_ZONE=web_unlocker1
export ANTHROPIC_API_KEY=...       # extraction LLM

python -m groundtruth.ingest --url https://shop.example/catalog \
    --out examples/live_catalog.jsonl
```

What happens, and why it stays trustworthy:

1. **Fetch** — `BrightDataClient` calls the Bright Data Web Unlocker
   (`POST /request`, `format=raw` + `data_format=markdown`) and gets clean
   markdown for the page. Credentials are read from the environment, never code.
2. **Extract (soft contract)** — an LLM proposes structured records, instructed to
   copy every `source_fact` **verbatim** from the page.
3. **Ground (hard contract)** — `sources.extract` then runs a deterministic check:
   each proposed fact must appear, normalized, on the fetched page. Facts that
   don't are dropped; a record with no grounded facts is discarded.

This is the same anti-hallucination principle as the downstream gate, applied at
ingestion: **nothing enters the catalog that isn't traceable to the live source.**
The records it emits are ordinary `Record` objects, so the rest of the pipeline —
including the gate — runs over live-scraped data unchanged.

## Notes

- **Example data is synthetic.** The product names, URLs (`https://example.com/...`),
  and specifications in `examples/catalog.jsonl` are invented. The
  energy-equipment domain (transformers, substations, switchgear) is used only
  because it is a clean, public example of a catalog where most items are
  configured to specification and priced on request — exactly the setting where
  hallucinated numbers do the most damage.
- Licensed under the [MIT License](LICENSE).
```
