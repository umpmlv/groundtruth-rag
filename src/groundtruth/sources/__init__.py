"""Ingestion sources: adapters that turn external data into Record objects.

Everything here is upstream of retrieve/generate/validate. A source's only job is
to emit `groundtruth.schema.Record` objects; the rest of the pipeline does not
care where they came from. The first adapter is Bright Data Web Unlocker
(live web pages), paired with a grounded LLM extractor.
"""
