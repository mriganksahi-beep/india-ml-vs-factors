"""Polite HTTP access to NSE's public archives.

NSE's archive hosts reject requests without browser-like headers and throttle
fast clients. Requests are paced and retried; a 404 is a normal answer (no
file for that date), anything else is retried and then reported.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


@dataclass
class FetchResult:
    url: str
    status: str          # "ok", "missing" (HTTP 404/403 on an archive path) or "error"
    content: bytes | None
    detail: str = ""


class PoliteClient:
    def __init__(self, pause_seconds: float = 0.4, retries: int = 3, timeout: float = 30.0):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.pause, self.retries, self.timeout = pause_seconds, retries, timeout

    def get(self, url: str) -> FetchResult:
        last = ""
        for attempt in range(1, self.retries + 1):
            time.sleep(self.pause)
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                last = f"{type(exc).__name__}: {exc}"
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200 and r.content:
                return FetchResult(url, "ok", r.content)
            if r.status_code in (403, 404):
                # NSE answers 404 (and sometimes 403) for dates with no file.
                return FetchResult(url, "missing", None, f"HTTP {r.status_code}")
            last = f"HTTP {r.status_code}"
            time.sleep(2 ** attempt)
        return FetchResult(url, "error", None, last)
