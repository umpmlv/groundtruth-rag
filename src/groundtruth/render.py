"""Pre-computed cases -> a self-contained HTML demo page.

The styling is inline so the page opens standalone with no external assets.
Case order: standard -> non-standard (an exact match first, then an honest
boundary case where the gate refuses to invent details).
"""

from __future__ import annotations

import html as _html
from pathlib import Path

from groundtruth.validate import _all_strings

_CASE_LABEL = {
    "standard": "Standard",
    "custom": "Non-standard",
    "hard": "Hard / off-family",
}

_STYLE = """
:root {
  --bg: #0e1116; --surface: #161b22; --line: #283039;
  --text: #e6edf3; --muted: #8b949e; --accent: #6ee7b7;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.demo-wrap { max-width: 1180px; margin: 0 auto; padding: 56px 32px 80px; }
.eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: 12px;
  color: var(--accent); margin: 0 0 8px; }
h1 { font-size: 34px; margin: 0 0 10px; }
.subtitle { color: var(--muted); max-width: 720px; }
.meta { display: flex; gap: 18px; flex-wrap: wrap; font-family: monospace;
  font-size: 13px; color: var(--muted); margin: 16px 0 8px; }
.note { color: var(--muted); }
.case { border-top: 1px solid var(--line); padding: 28px 0; }
.case .eyebrow { color: var(--accent); }
.story-grid { display: grid; grid-template-columns: 1fr 1.2fr 1fr; gap: 22px; margin-top: 14px; }
.story-grid h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .1em;
  color: var(--muted); margin: 0 0 8px; }
.story-grid pre { white-space: pre-wrap; background: var(--surface);
  border: 1px solid var(--line); border-radius: 10px; padding: 12px; font-size: 14px; }
.positions { list-style: none; padding: 0; margin: 0; }
.positions li { padding: 8px 0; border-bottom: 1px solid var(--line); font-size: 14px; }
.conf { font-family: monospace; font-size: 11px; text-transform: uppercase;
  color: var(--accent); padding: 1px 6px; border: 1px solid var(--line); border-radius: 999px; }
.src { color: var(--accent); font-size: 13px; text-decoration: none; }
.method-note, .next-step { border-top: 1px solid var(--line); padding-top: 20px;
  margin-top: 28px; color: var(--muted); }
@media (max-width: 820px) { .story-grid { grid-template-columns: 1fr; } }
"""


def _case_html(case: dict) -> str:
    ans = case["answer"]
    positions = (
        "".join(
            f"<li>{_html.escape(p.get('title', ''))} "
            f'<span class="conf">{_html.escape(p.get("confidence", ""))}</span> '
            f'<a class="src" href="{_html.escape(p.get("source_url", ""))}">Source &#8599;</a></li>'
            for p in ans["selection"]
        )
        or "<li>No matching items found in the catalog</li>"
    )
    missing = "".join(
        f"<li>{_html.escape(m)}</li>" for m in ans.get("missing_for_offer", [])
    )
    blocks = " ".join(
        _html.escape(b.get("text") or " ".join(_all_strings(b)))
        for b in ans["draft_offer"]["body_blocks"]
    )
    return f"""
    <section class="case">
      <p class="eyebrow">Case {case["order"]} &middot; {_html.escape(_CASE_LABEL.get(case["kind"], case["kind"]))}</p>
      <div class="story-grid">
        <article><h3>Request</h3><pre>{_html.escape(case["request"])}</pre></article>
        <article><h3>Selection</h3><ul class="positions">{positions}</ul>
          <p class="note">{blocks}</p></article>
        <article><h3>Needs clarification before quote</h3><ul>{missing}</ul></article>
      </div>
    </section>"""


def render_demo(cases: list[dict], stats: dict) -> str:
    cases = sorted(cases, key=lambda c: c["order"])
    body = "".join(_case_html(c) for c in cases)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>groundtruth-rag &middot; trustworthy RAG demo</title>
<style>{_STYLE}</style></head>
<body><main class="demo-wrap">
  <p class="eyebrow">Demo</p>
  <h1>groundtruth-rag</h1>
  <p class="subtitle">Hybrid retrieval over a synthetic equipment catalog, an LLM
     selection step, and a deterministic anti-hallucination gate. Every fact traces
     to a source; non-standard items never get an invented price.</p>
  <p class="meta"><span>{_html.escape(str(stats["categories"]))} categories</span>
     <span>{_html.escape(str(stats["cards"]))} product cards</span>
     <span>{_html.escape(str(stats["fixed_price_pct"]))}% with a fixed price</span>
     <span>offline / no API key</span></p>
  <p class="note">Example data is synthetic. Prices are mostly "on request"; the
     demo does not compute a price for a non-standard item.</p>
  {body}
  <section class="method-note"><h2>How it stays grounded</h2>
    <p>Every selected item and every number in the draft traces back to a source
       fact; a fabricated number is rejected by the gate, and a non-standard item's
       price is never calculated automatically.</p></section>
</main></body></html>"""


def write_demo(cases: list[dict], stats: dict, out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_demo(cases, stats), encoding="utf-8")
