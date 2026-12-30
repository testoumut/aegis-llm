from __future__ import annotations

import hmac
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable


def verify_api_key(provided: str | None, expected: str) -> bool:
    """Verify an API key using constant-time comparison to prevent timing leaks."""
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


class TokenBucketRateLimiter:
    """Thread-safe in-memory per-client token-bucket rate limiter."""

    def __init__(
        self,
        rate_limit_rpm: int,
        *,
        burst: int | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_limit_rpm <= 0:
            raise ValueError("rate_limit_rpm must be a positive integer.")

        self.rate_limit_rpm = rate_limit_rpm
        self.capacity = float(burst if burst is not None else rate_limit_rpm)
        self.refill_rate_per_sec = float(rate_limit_rpm) / 60.0
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Consume one token for client_key. Returns (allowed, retry_after_seconds)."""
        now = self._time_fn()
        with self._lock:
            tokens, last_ts = self._buckets.get(client_key, (self.capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(self.capacity, tokens + elapsed * self.refill_rate_per_sec)

            if tokens >= 1.0:
                self._buckets[client_key] = (tokens - 1.0, now)
                return True, 0

            self._buckets[client_key] = (tokens, now)
            deficit = 1.0 - tokens
            retry_after = max(1, math.ceil(deficit / self.refill_rate_per_sec))
            return False, retry_after


class MetricsRegistry:
    """Thread-safe Prometheus text exposition metrics registry for AegisLLM Gateway."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_total: dict[tuple[str, str], int] = defaultdict(int)
        self._guard_latency_ms_sum: float = 0.0
        self._guard_latency_ms_count: int = 0
        self._rate_limit_rejections_total: int = 0
        self._auth_failures_total: int = 0

    def record_request(
        self,
        endpoint: str,
        decision: str,
        latency_ms: float | None = None,
    ) -> None:
        with self._lock:
            self._requests_total[(endpoint, decision)] += 1
            if latency_ms is not None:
                self._guard_latency_ms_sum += float(latency_ms)
                self._guard_latency_ms_count += 1

    def record_rate_limit_rejection(self) -> None:
        with self._lock:
            self._rate_limit_rejections_total += 1

    def record_auth_failure(self) -> None:
        with self._lock:
            self._auth_failures_total += 1

    @staticmethod
    def _escape_label(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    def render_prometheus(self) -> str:
        """Render all counters and latency totals in Prometheus 0.0.4 text format."""
        with self._lock:
            req_items = sorted(self._requests_total.items())
            lat_sum = self._guard_latency_ms_sum
            lat_count = self._guard_latency_ms_count
            rate_rejects = self._rate_limit_rejections_total
            auth_fails = self._auth_failures_total

        lines: list[str] = [
            "# HELP aegis_requests_total Total guarded requests processed by endpoint and decision.",
            "# TYPE aegis_requests_total counter",
        ]
        for (endpoint, decision), count in req_items:
            ep = self._escape_label(endpoint)
            dec = self._escape_label(decision)
            lines.append(f'aegis_requests_total{{endpoint="{ep}",decision="{dec}"}} {count}')

        lines.extend(
            [
                "# HELP aegis_guard_latency_ms_sum Cumulative defense evaluation latency in milliseconds.",
                "# TYPE aegis_guard_latency_ms_sum counter",
                f"aegis_guard_latency_ms_sum {lat_sum:.6f}",
                "# HELP aegis_guard_latency_ms_count Total number of guard latency observations.",
                "# TYPE aegis_guard_latency_ms_count counter",
                f"aegis_guard_latency_ms_count {lat_count}",
                "# HELP aegis_rate_limit_rejections_total Total requests rejected with HTTP 429.",
                "# TYPE aegis_rate_limit_rejections_total counter",
                f"aegis_rate_limit_rejections_total {rate_rejects}",
                "# HELP aegis_auth_failures_total Total requests rejected with HTTP 401.",
                "# TYPE aegis_auth_failures_total counter",
                f"aegis_auth_failures_total {auth_fails}",
                "",
            ]
        )
        return "\n".join(lines)
