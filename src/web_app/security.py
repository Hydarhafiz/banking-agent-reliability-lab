"""Security helpers: constant-time passcode comparison and sliding-window rate limiter."""

from __future__ import annotations

import hmac
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request


def verify_sandbox_passcode(provided: str | None, expected: str | None) -> bool:
    """Compare provided X-Sandbox-Passcode against server secret in constant time."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def extract_client_ip(request: Request) -> str:
    """Extract client IP address, respecting X-Forwarded-For when proxied."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a sliding-window rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_s: int


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int = 20,
        window_seconds: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, client_key: str) -> RateLimitDecision:
        """Record a request if under the window limit, else return retry delay."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            self._prune_stale_buckets(cutoff)
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self.window_seconds) - now))
                return RateLimitDecision(allowed=False, remaining=0, retry_after_s=retry_after)

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            return RateLimitDecision(allowed=True, remaining=remaining, retry_after_s=0)

    def _prune_stale_buckets(self, cutoff: float) -> None:
        empty_keys: list[str] = []
        for key, bucket in self._buckets.items():
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if not bucket:
                empty_keys.append(key)
        for key in empty_keys:
            del self._buckets[key]
