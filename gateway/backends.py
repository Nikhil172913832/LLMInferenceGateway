"""
backends.py — backend pool with EWMA scoring and circuit breaker integration.

Peak EWMA (same algorithm as Envoy's least_request with EWMA):
  score = ewma_latency * max(in_flight, 1)

Selection: argmin(score) over non-OPEN backends.
If all backends are OPEN, fall back to the one with fewest consecutive failures.

Why Peak EWMA instead of just EWMA?
  A backend with 50ms EWMA but 10 in-flight requests is actually busier than
  one with 80ms EWMA and 1 in-flight. Multiplying by in_flight accounts for
  queuing at the backend.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

from gateway.circuit_breaker import CircuitBreaker, CBState
from gateway.config import settings

log = logging.getLogger(__name__)


@dataclass
class Backend:
    url: str

    # EWMA state
    ewma_latency: float = field(init=False)
    _last_update: float = field(default_factory=time.monotonic, init=False)
    _in_flight: int = field(default=0, init=False)
    _in_flight_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    # Circuit breaker
    circuit_breaker: CircuitBreaker = field(init=False)

    def __post_init__(self) -> None:
        self.ewma_latency = settings.ewma_initial_latency
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=settings.cb_failure_threshold,
            recovery_time=settings.cb_recovery_time,
            half_open_max_calls=settings.cb_half_open_max_calls,
        )

    # ── EWMA update ──────────────────────────────────────────────────────────

    def update_ewma(self, observed: float) -> None:
        """
        Time-decayed EWMA update. Alpha depends on how long since last observation.
        This prevents a busy backend from having a stale (too-low) score just
        because it hasn't been sampled recently.
        """
        now = time.monotonic()
        elapsed = now - self._last_update
        alpha = 1.0 - math.exp(-elapsed / settings.ewma_decay_window)
        self.ewma_latency = alpha * observed + (1.0 - alpha) * self.ewma_latency
        self._last_update = now

    # ── Score for selection ──────────────────────────────────────────────────

    @property
    def score(self) -> float:
        """Lower is better. Penalizes both slow and loaded backends."""
        return self.ewma_latency * max(self._in_flight, 1)

    # ── In-flight tracking ───────────────────────────────────────────────────

    async def increment_in_flight(self) -> None:
        async with self._in_flight_lock:
            self._in_flight += 1

    async def decrement_in_flight(self) -> None:
        async with self._in_flight_lock:
            self._in_flight = max(0, self._in_flight - 1)

    @property
    def in_flight(self) -> int:
        return self._in_flight

    # ── State helpers ────────────────────────────────────────────────────────

    @property
    def is_available(self) -> bool:
        return self.circuit_breaker.state != CBState.OPEN

    def __repr__(self) -> str:
        return (
            f"Backend(url={self.url!r}, "
            f"ewma={self.ewma_latency:.3f}s, "
            f"score={self.score:.3f}, "
            f"in_flight={self._in_flight}, "
            f"cb={self.circuit_breaker.state.value})"
        )


class BackendPool:
    """
    Manages the set of backends.
    Owns a single shared httpx.AsyncClient per backend for connection reuse.
    """

    def __init__(self) -> None:
        self.backends: list[Backend] = [
            Backend(url=url) for url in settings.backend_urls
        ]
        # One httpx client per backend; reuses TCP connections.
        limits = httpx.Limits(
            max_connections=settings.backend_max_connections,
            max_keepalive_connections=settings.backend_keepalive_connections,
        )
        self._clients: dict[str, httpx.AsyncClient] = {
            b.url: httpx.AsyncClient(
                base_url=b.url,
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=settings.stream_first_token_timeout,
                    write=10.0,
                    pool=5.0,
                ),
                limits=limits,
            )
            for b in self.backends
        }
        log.info("Backend pool initialized with %d backends", len(self.backends))

    async def close(self) -> None:
        for client in self._clients.values():
            await client.aclose()

    def client_for(self, backend: Backend) -> httpx.AsyncClient:
        return self._clients[backend.url]

    # ── Routing ──────────────────────────────────────────────────────────────

    async def pick(self) -> Optional[Backend]:
        """
        Pick the backend with the lowest Peak EWMA score.
        Filters out OPEN circuit breakers first.
        Falls back to the least-bad backend if all CBs are open.
        """
        candidates: list[Backend] = []
        for b in self.backends:
            if await b.circuit_breaker.allow_request():
                candidates.append(b)

        if not candidates:
            # All CBs open. Emergency fallback: pick by lowest consecutive failures.
            log.warning("All backends have open circuit breakers — emergency fallback")
            candidates = sorted(
                self.backends,
                key=lambda b: b.circuit_breaker._consecutive_failures,
            )
            return candidates[0] if candidates else None

        return min(candidates, key=lambda b: b.score)

    def status(self) -> list[dict]:
        return [
            {
                "url": b.url,
                "ewma_latency": round(b.ewma_latency, 4),
                "score": round(b.score, 4),
                "in_flight": b.in_flight,
                "circuit_breaker": b.circuit_breaker.state.value,
            }
            for b in self.backends
        ]
