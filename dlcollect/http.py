"""Polite HTTP: per-client request spacing, exponential backoff on 429/5xx/transport errors."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import httpx

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
UA = "deadlock-collector/0.1 (+research; python-httpx)"


class HTTPFail(Exception):
    def __init__(self, url: str, status: int | None, msg: str = ""):
        super().__init__(f"{status} {url} {msg}".strip())
        self.url, self.status = url, status


class PoliteClient:
    """Thread-safe client that spaces request *starts* by `min_interval` seconds."""

    def __init__(self, min_interval: float = 0.2, max_retries: int = 6, read_timeout: float = 120.0):
        self.min_interval, self.max_retries = min_interval, max_retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(30.0, read=read_timeout),
            follow_redirects=True,
            headers={"User-Agent": UA},
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        if slot > now:
            time.sleep(slot - now)

    def _backoff(self, attempt: int, retry_after: str | None) -> None:
        delay = min(90.0, 2.0 * 2**attempt) + random.uniform(0, 1.5)
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        time.sleep(delay)

    def _open(self, url: str, params: dict | None) -> httpx.Response:
        """Send a streaming GET, retrying the connect/status phase only."""
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                r = self._client.send(self._client.build_request("GET", url, params=params), stream=True)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = e
                if attempt < self.max_retries:
                    self._backoff(attempt, None)
                continue
            if r.status_code in RETRY_STATUS:
                last = HTTPFail(url, r.status_code)
                retry_after = r.headers.get("retry-after")
                r.close()
                if attempt < self.max_retries:
                    self._backoff(attempt, retry_after)
                continue
            if r.status_code >= 400:
                r.close()
                raise HTTPFail(url, r.status_code)
            return r
        if isinstance(last, HTTPFail):
            raise last
        raise HTTPFail(url, None, f"transport: {last!r}")

    @contextmanager
    def stream(self, url: str, params: dict | None = None) -> Iterator[httpx.Response]:
        """Streaming GET. Errors raised while the caller reads the body are not retried here."""
        r = self._open(url, params)
        try:
            yield r
        finally:
            r.close()

    def get_json(self, url: str, params: dict | None = None):
        with self.stream(url, params=params) as r:
            r.read()
            return r.json()

    def close(self) -> None:
        self._client.close()
