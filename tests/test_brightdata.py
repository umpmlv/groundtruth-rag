"""Bright Data Web Unlocker client — request shape, auth, and error mapping.

No network: a fake opener is injected to capture the outgoing request.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from groundtruth.sources.brightdata import BrightDataClient, BrightDataError


class _FakeResp:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return self._data


def test_fetch_builds_unlocker_request_and_returns_body():
    captured: dict = {}

    def opener(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["auth"] = req.headers.get("Authorization")
        return _FakeResp(b"# Page\nhello world")

    client = BrightDataClient(api_key="secret", zone="web_unlocker1", opener=opener)
    out = client.fetch("https://shop.example/p")

    assert out == "# Page\nhello world"
    assert captured["url"] == "https://api.brightdata.com/request"
    assert captured["body"] == {
        "zone": "web_unlocker1",
        "url": "https://shop.example/p",
        "format": "raw",
        "data_format": "markdown",
    }
    assert captured["auth"] == "Bearer secret"


def test_fetch_raw_html_omits_data_format():
    captured: dict = {}

    def opener(req, timeout=None):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(b"<html></html>")

    client = BrightDataClient(api_key="k", zone="z", opener=opener)
    client.fetch("https://shop.example/p", markdown=False)
    assert "data_format" not in captured["body"]


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)
    with pytest.raises(BrightDataError, match="BRIGHTDATA_API_KEY"):
        BrightDataClient()


def test_http_error_is_wrapped(monkeypatch):
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)

    def opener(req, timeout=None):
        raise urllib.error.HTTPError(
            "u", 403, "Forbidden", {}, io.BytesIO(b"unknown zone")
        )

    client = BrightDataClient(api_key="k", zone="z", opener=opener)
    with pytest.raises(BrightDataError, match="403"):
        client.fetch("https://shop.example/p")


def test_zone_defaults_to_web_unlocker1():
    client = BrightDataClient(api_key="k", opener=lambda *a, **k: _FakeResp(b""))
    assert client._zone == "web_unlocker1"
