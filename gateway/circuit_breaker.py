"""
circuit_breaker.py — three-state machine per backend.

States: CLOSED → OPEN → HALF_OPEN → CLOSED (or back to OPEN)

Design notes:
- State is in-process per gateway replica. No shared Redis.
  Each replica discovers failure independently. This is intentional —
  shared CB state adds a coordination failure surface.
- EWMA handles soft degradation (slow backends). CB handles hard failure
  (dead backends that return fast 5xx — those look "good" to EWMA).
"""
from __future__ import annotations

import asyncio
import time
from enum import Enum
from dataclasses import dataclass, field


class CBState(Enum):
    CLOSED = "closed"      # healthy, traffic passes through
    OPEN = "open"          # tripped, reject all requests
    HALF_OPEN = "half_open"  # probing, let one request through


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5       # consecutive failures to trip
    recovery_time: float = 30.0      # seconds before probing
    half_open_max_calls: int = 1     # probes before deciding

    _state: CBState = field(default=CBState.CLOSED, init=False)
    _consecutive_failures: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _half_open_calls: int = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def state(self) -> CBState:
        return self._state

    async def allow_request(self) -> bool:
        """Returns True if the request should be forwarded."""
        async with self._lock:
            if self._state == CBState.CLOSED:
                return True

            if self._state == CBState.OPEN:
                if time.monotonic() - self._last_failure_time >= self.recovery_time:
                    # Time to probe. Transition to half-open.
                    self._state = CBState.HALF_OPEN
                    self._half_open_calls = 0
                    return True
                return False

            # HALF_OPEN — allow up to half_open_max_calls probes
            if self._half_open_calls < self.half_open_max_calls:
                self._half_open_calls += 1
                return True
            return False

    async def record_success(self) -> None:
        async with self._lock:
            self._consecutive_failures = 0
            if self._state in (CBState.HALF_OPEN, CBState.OPEN):
                self._state = CBState.CLOSED

    async def record_failure(self) -> None:
        async with self._lock:
            self._last_failure_time = time.monotonic()
            self._consecutive_failures += 1

            if self._state == CBState.HALF_OPEN:
                # Probe failed. Back to OPEN. Double the recovery time
                # (simple exponential backoff; cap at 5 minutes).
                self.recovery_time = min(self.recovery_time * 2, 300.0)
                self._state = CBState.OPEN

            elif self._state == CBState.CLOSED:
                if self._consecutive_failures >= self.failure_threshold:
                    self._state = CBState.OPEN

    def state_label(self) -> str:
        """String label for Prometheus gauge."""
        return self._state.value
