"""
cache.py — Semantic cache implementation using sentence-transformers and FAISS.
Two-layer architecture:
1. Exact match (dict lookup based on SHA256 of normalized prompt)
2. Semantic match (FAISS IndexFlatIP for cosine similarity)
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import faiss
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from gateway.config import settings

log = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    id: str
    prompt_hash: str
    response: str
    model_version: str
    created_at: float
    hit_count: int = 0
    # We do NOT store the embedding vector in the Python object to save memory;
    # it lives in the FAISS index.


class SemanticCache:
    def __init__(self) -> None:
        self.enabled = settings.cache_enabled
        if not self.enabled:
            log.info("Semantic cache is disabled.")
            return

        if SentenceTransformer is None:
            log.warning("sentence-transformers not installed. Cache disabled.")
            self.enabled = False
            return

        log.info(f"Initializing embedding model: {settings.embedding_model}")
        # Run in a separate thread to avoid blocking if we instantiated it dynamically
        self.encoder = SentenceTransformer(settings.embedding_model)
        self.embedding_dim = self.encoder.get_sentence_embedding_dimension()

        # FAISS index for inner product (cosine similarity for normalized vectors)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # ID mapping: FAISS uses integer IDs, we map them to our string UUIDs
        # faiss.IndexIDMap adds ID mapping capability to the underlying flat index
        self.index = faiss.IndexIDMap(self.index)

        self._metadata: dict[str, CacheEntry] = {}  # uuid -> CacheEntry
        self._exact_match: dict[str, str] = {}      # prompt_hash -> uuid
        self._next_faiss_id: int = 0
        self._faiss_id_to_uuid: dict[int, str] = {}
        
        self._lock = asyncio.Lock()

        log.info(f"Semantic cache initialized (dim={self.embedding_dim})")

    def _normalize_prompt(self, prompt: str) -> str:
        """Strip whitespace and lowercase to maximize exact cache hits."""
        return " ".join(prompt.split()).lower()

    def _hash_prompt(self, normalized_prompt: str) -> str:
        return hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest()

    async def get(self, prompt: str) -> Optional[str]:
        if not self.enabled:
            return None

        normalized = self._normalize_prompt(prompt)
        prompt_hash = self._hash_prompt(normalized)

        async with self._lock:
            # 1. Exact match fast path
            if prompt_hash in self._exact_match:
                entry_id = self._exact_match[prompt_hash]
                entry = self._metadata.get(entry_id)
                if entry and entry.model_version == settings.model_version:
                    # Check TTL
                    if time.monotonic() - entry.created_at < settings.cache_ttl:
                        entry.hit_count += 1
                        log.debug("Cache HIT (exact)")
                        return entry.response
                    else:
                        # Expired, clean up exact match dict
                        del self._exact_match[prompt_hash]

        # 2. Semantic match path
        # Generate embedding (CPU bound, run in executor)
        loop = asyncio.get_running_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self.encoder.encode(normalized, normalize_embeddings=True)
        )
        
        # Reshape for FAISS: (1, dim)
        embedding_matrix = np.array([embedding]).astype('float32')

        async with self._lock:
            if self.index.ntotal == 0:
                return None

            # Search FAISS (k=1, we only want the closest match)
            # D = distances (similarities), I = indices
            D, I = self.index.search(embedding_matrix, k=1)
            
            similarity = float(D[0][0])
            faiss_id = int(I[0][0])

            if similarity >= settings.cache_similarity_threshold:
                entry_id = self._faiss_id_to_uuid.get(faiss_id)
                if entry_id:
                    entry = self._metadata.get(entry_id)
                    if entry and entry.model_version == settings.model_version:
                        if time.monotonic() - entry.created_at < settings.cache_ttl:
                            entry.hit_count += 1
                            log.debug("Cache HIT (semantic, sim=%.3f)", similarity)
                            return entry.response
                        
            log.debug("Cache MISS (best sim=%.3f)", similarity if faiss_id != -1 else 0.0)
            return None

    async def put(self, prompt: str, response: str) -> None:
        if not self.enabled:
            return

        normalized = self._normalize_prompt(prompt)
        prompt_hash = self._hash_prompt(normalized)
        entry_id = str(uuid.uuid4())

        # Generate embedding
        loop = asyncio.get_running_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self.encoder.encode(normalized, normalize_embeddings=True)
        )
        embedding_matrix = np.array([embedding]).astype('float32')

        async with self._lock:
            # Create metadata entry
            entry = CacheEntry(
                id=entry_id,
                prompt_hash=prompt_hash,
                response=response,
                model_version=settings.model_version,
                created_at=time.monotonic(),
            )
            self._metadata[entry_id] = entry
            
            # Exact match pointer
            self._exact_match[prompt_hash] = entry_id

            # Add to FAISS index
            faiss_id = self._next_faiss_id
            self._next_faiss_id += 1
            self._faiss_id_to_uuid[faiss_id] = entry_id
            
            id_array = np.array([faiss_id]).astype('int64')
            self.index.add_with_ids(embedding_matrix, id_array)

            log.debug("Cache PUT (id=%s)", entry_id)

    async def stats(self) -> dict:
        async with self._lock:
            return {
                "enabled": self.enabled,
                "size": self.index.ntotal if self.enabled else 0,
                "threshold": settings.cache_similarity_threshold,
                "model_version": settings.model_version,
            }
