"""Bright Data Web Unlocker client: fetch a live page as markdown (or raw HTML).

Wraps the Direct API (`POST https://api.brightdata.com/request`). Credentials come
from the environment, never from code:

    BRIGHTDATA_API_KEY   Bright Data API token (required)
    BRIGHTDATA_ZONE      Web Unlocker zone name (default "web_unlocker1")

No third-party dependency: uses `urllib` from the stdlib. The Web Unlocker request
shape is `{"zone", "url", "format": "raw", "data_format": "markdown"}` — `format`
controls the response wrapper, `data_format="markdown"` transforms the page into
clean markdown that the extractor can read.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

API_URL = "https://api.brightdata.com/request"
DEFAULT_ZONE = "web_unlocker1"


class BrightDataError(RuntimeError):
    """Raised for missing credentials or a failed Web Unlocker request."""


class BrightDataClient:
    """Minimal Web Unlocker client. `fetch(url)` returns the page as markdown."""

    def __init__(
        self,
        api_key: str | None = None,
        zone: str | None = None,
        *,
        timeout: int = 60,
        opener=None,
    ) -> None:
        self._api_key = api_key or os.environ.get("BRIGHTDATA_API_KEY")
        if not self._api_key:
            raise BrightDataError("BRIGHTDATA_API_KEY is not set")
        self._zone = zone or os.environ.get("BRIGHTDATA_ZONE", DEFAULT_ZONE)
        self._timeout = timeout
        # `opener` is an injection seam for tests: any callable(request, timeout)
        # returning an object with .read(). Defaults to urllib.request.urlopen.
        self._opener = opener or urllib.request.urlopen

    def fetch(self, url: str, *, markdown: bool = True) -> str:
        """Fetch `url` through the Web Unlocker. Returns markdown by default."""
        payload: dict = {"zone": self._zone, "url": url, "format": "raw"}
        if markdown:
            payload["data_format"] = "markdown"
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with self._opener(req, timeout=self._timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise BrightDataError(f"Bright Data HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise BrightDataError(f"Bright Data request failed: {exc.reason}") from exc
