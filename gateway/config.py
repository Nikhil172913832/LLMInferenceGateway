"""
config.py — all configuration from environment.
Nothing is hardcoded here; Docker Compose / K8s injects everything.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _list(key: str, default: str) -> list[str]:
    """Parse a comma-separated env var into a list, stripping blanks."""
    raw = os.getenv(key, default)
    return [s.strip() for s in raw.split(",") if s.strip()]


def _int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).lower() in ("1", "true", "yes")


@dataclass
class Settings:
    # ── Backend pool ────────────────────────────────────────────────────────
    backend_urls: list[str] = field(
        default_factory=lambda: _list(
            "BACKEND_URLS", "http://localhost:8001"
        )
    )

    # ── EWMA ────────────────────────────────────────────────────────────────
    ewma_decay_window: float = field(
        default_factory=lambda: _float("EWMA_DECAY_WINDOW", 10.0)
    )
    ewma_initial_latency: float = field(
        default_factory=lambda: _float("EWMA_INITIAL_LATENCY", 1.0)
    )

    # ── Circuit Breaker ──────────────────────────────────────────────────────
    cb_failure_threshold: int = field(
        default_factory=lambda: _int("CB_FAILURE_THRESHOLD", 5)
    )
    cb_recovery_time: float = field(
        default_factory=lambda: _float("CB_RECOVERY_TIME", 30.0)
    )
    cb_half_open_max_calls: int = field(
        default_factory=lambda: _int("CB_HALF_OPEN_MAX_CALLS", 1)
    )

    # ── Semantic Cache ───────────────────────────────────────────────────────
    cache_enabled: bool = field(
        default_factory=lambda: _bool("CACHE_ENABLED", True)
    )
    cache_similarity_threshold: float = field(
        default_factory=lambda: _float("CACHE_SIMILARITY_THRESHOLD", 0.92)
    )
    cache_ttl: int = field(
        default_factory=lambda: _int("CACHE_TTL", 3600)
    )
    cache_max_exact_entries: int = field(
        default_factory=lambda: _int("CACHE_MAX_EXACT_ENTRIES", 10000)
    )
    cache_rebuild_interval: int = field(
        default_factory=lambda: _int("CACHE_REBUILD_INTERVAL", 300)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    # ── Model version tag (bump to invalidate cache) ─────────────────────────
    model_version: str = field(
        default_factory=lambda: os.getenv("GATEWAY_MODEL_VERSION", "v1")
    )

    # ── Concurrency ──────────────────────────────────────────────────────────
    max_concurrent_requests: int = field(
        default_factory=lambda: _int("MAX_CONCURRENT_REQUESTS", 200)
    )
    backend_max_connections: int = field(
        default_factory=lambda: _int("BACKEND_MAX_CONNECTIONS", 50)
    )
    backend_keepalive_connections: int = field(
        default_factory=lambda: _int("BACKEND_KEEPALIVE_CONNECTIONS", 20)
    )

    # ── Streaming ────────────────────────────────────────────────────────────
    stream_first_token_timeout: float = field(
        default_factory=lambda: _float("STREAM_FIRST_TOKEN_TIMEOUT", 60.0)
    )
    sse_keepalive_interval: float = field(
        default_factory=lambda: _float("SSE_KEEPALIVE_INTERVAL", 15.0)
    )

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )


# Module-level singleton — import this everywhere.
settings = Settings()
