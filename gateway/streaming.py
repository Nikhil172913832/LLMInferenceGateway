"""
streaming.py — SSE streaming proxy logic.
Reads chunks from the backend httpx.AsyncClient and yields them as a FastAPI StreamingResponse.
Handles mid-stream errors by injecting an SSE error event and updating backend health.
"""
from __future__ import annotations

import logging
import time
from typing import AsyncGenerator, Callable

import httpx
from fastapi.responses import StreamingResponse
from fastapi import Request

from gateway.backends import Backend

log = logging.getLogger(__name__)


async def proxy_stream(
    request: Request,
    backend: Backend,
    client: httpx.AsyncClient,
    method: str,
    path: str,
    headers: dict,
    json_body: dict,
    on_complete: Callable[[float, bool], None],
) -> StreamingResponse:
    """
    Proxies an SSE stream from the backend to the client.
    on_complete is a callback invoked when the stream ends: on_complete(elapsed_time, is_success)
    """
    start_time = time.monotonic()

    async def _stream_generator() -> AsyncGenerator[str, None]:
        success = True
        try:
            # We use send() instead of request() to get access to the raw byte stream
            # while respecting connection pooling and limits.
            req = client.build_request(
                method=method,
                url=path,
                headers=headers,
                json=json_body,
            )
            
            # Note: httpx stream() context manager requires an async context
            async with client.stream(
                req.method,
                req.url,
                headers=req.headers,
                json=json_body, # json is re-serialized by httpx if passed to stream
            ) as response:
                if response.status_code != 200:
                    log.warning("Backend %s returned status %d", backend.url, response.status_code)
                    success = False
                    # Read the error body and yield it as an SSE error
                    error_body = await response.aread()
                    yield f"data: {{\"error\": \"backend_error\", \"status\": {response.status_code}, \"details\": {error_body.decode('utf-8', errors='replace')}}}\n\n"
                    return

                # Read line by line. SSE chunks end with \n\n, but httpx.aiter_lines() yields lines without the \n.
                # OpenAI streams usually send `data: {...}` lines.
                async for line in response.aiter_lines():
                    if await request.is_disconnected():
                        log.info("Client disconnected early from stream")
                        success = False
                        break

                    if line:
                        yield f"{line}\n"
                    else:
                        # Empty line means end of the SSE chunk
                        yield "\n"

                    # Optional: We could parse the tokens here if we wanted to cache the full response
                    # For now, we are just a pure proxy for latency.

        except httpx.RequestError as e:
            log.error("Network error streaming from backend %s: %s", backend.url, str(e))
            success = False
            yield f"data: {{\"error\": \"backend_network_error\", \"details\": \"{str(e)}\"}}\n\n"

        except Exception as e:
            log.exception("Unexpected error streaming from backend %s", backend.url)
            success = False
            yield f"data: {{\"error\": \"gateway_internal_error\", \"details\": \"{str(e)}\"}}\n\n"

        finally:
            elapsed = time.monotonic() - start_time
            on_complete(elapsed, success)

    return StreamingResponse(
        _stream_generator(),
        media_type="text/event-stream",
        # Set headers to prevent buffering in proxies (Nginx, etc.)
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Nginx specific
        },
    )
