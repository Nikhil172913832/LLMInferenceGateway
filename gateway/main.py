"""
main.py — FastAPI application entrypoint.
Wires together the router, cache, and backend pool.
"""
import asyncio
import logging
import time
from typing import AsyncGenerator

from fastapi import FastAPI, Request, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from gateway.backends import BackendPool
from gateway.cache import SemanticCache
from gateway.streaming import proxy_stream
from gateway import metrics
from gateway.config import settings

logging.basicConfig(level=settings.log_level)
log = logging.getLogger("gateway")

app = FastAPI(title="LLM Inference Gateway")

# Global state
backend_pool: BackendPool
cache: SemanticCache
concurrency_semaphore: asyncio.Semaphore


@app.on_event("startup")
async def startup() -> None:
    global backend_pool, cache, concurrency_semaphore
    backend_pool = BackendPool()
    cache = SemanticCache()
    concurrency_semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
    log.info("Gateway started.")


@app.on_event("shutdown")
async def shutdown() -> None:
    await backend_pool.close()
    log.info("Gateway shut down.")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "backends": backend_pool.status(),
        "cache": await cache.stats(),
    }


@app.get("/metrics")
async def get_metrics() -> Response:
    """Prometheus metrics endpoint."""
    # Update gauge metrics before serving
    for b in backend_pool.backends:
        metrics.gateway_backend_circuit_state.labels(b.url).set(
            0 if b.circuit_breaker.state.name == "CLOSED" else
            1 if b.circuit_breaker.state.name == "HALF_OPEN" else 2
        )
        metrics.gateway_backend_ewma_score.labels(b.url).set(b.score)
        metrics.gateway_in_flight_requests.labels(b.url).set(b.in_flight)

    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/completions")
async def completions(request: Request) -> Response:
    start_time = time.monotonic()
    
    # 1. Backpressure check
    if concurrency_semaphore.locked():
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent requests",
            headers={"Retry-After": "5"}
        )

    try:
        body = await request.json()
        prompt = body.get("prompt")
        stream = body.get("stream", False)
        bypass_cache = request.headers.get("X-Cache-Bypass", "false").lower() == "true"

        if not prompt:
            raise HTTPException(status_code=400, detail="Missing 'prompt' in request body")

        if not stream:
            raise HTTPException(status_code=400, detail="Gateway currently only supports stream=True")

        async with concurrency_semaphore:
            # 2. Cache lookup
            if cache.enabled and not bypass_cache:
                cached_response = await cache.get(prompt)
                if cached_response:
                    metrics.gateway_cache_hits_total.labels("semantic").inc() # Simplification for metrics
                    metrics.gateway_requests_total.labels("POST", "200").inc()
                    
                    async def synth_stream() -> AsyncGenerator[str, None]:
                        # Fake streaming for cached responses
                        yield f"data: {{\"choices\": [{{\"text\": {repr(cached_response)}}}]}}\n\n"
                        yield "data: [DONE]\n\n"
                        
                    return StreamingResponse(
                        synth_stream(),
                        media_type="text/event-stream",
                        headers={"X-Cache-Hit": "true"}
                    )
            
            if cache.enabled and not bypass_cache:
                metrics.gateway_cache_misses_total.inc()

            # 3. Backend routing
            backend = await backend_pool.pick()
            if not backend:
                log.error("No available backends")
                raise HTTPException(status_code=503, detail="No backends available")

            # 4. Forward request
            await backend.increment_in_flight()
            metrics.gateway_backend_requests_total.labels(backend.url, "started").inc()
            
            client = backend_pool.client_for(backend)

            def on_complete(elapsed: float, success: bool) -> None:
                # Fire and forget update
                asyncio.create_task(backend.decrement_in_flight())
                metrics.gateway_backend_latency_seconds.labels(backend.url).observe(elapsed)
                
                # Update EWMA and Circuit Breaker
                if success:
                    backend.update_ewma(elapsed)
                    asyncio.create_task(backend.circuit_breaker.record_success())
                    metrics.gateway_backend_requests_total.labels(backend.url, "success").inc()
                    # We would populate the cache here if we buffered the response,
                    # but for pure proxying, we'd need a way to intercept the chunks.
                    # Implementing response reconstruction from stream is left as an exercise
                    # for the final cache integration step.
                else:
                    asyncio.create_task(backend.circuit_breaker.record_failure())
                    metrics.gateway_backend_errors_total.labels(backend.url, "stream_failed").inc()

                # Request level latency
                req_elapsed = time.monotonic() - start_time
                metrics.gateway_request_latency_seconds.observe(req_elapsed)
                metrics.gateway_requests_total.labels("POST", "200" if success else "500").inc()

            # Pass request to streaming proxy
            return await proxy_stream(
                request=request,
                backend=backend,
                client=client,
                method="POST",
                path="/v1/completions",
                headers={"Content-Type": "application/json"},
                json_body=body,
                on_complete=on_complete
            )

    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error processing request")
        metrics.gateway_requests_total.labels("POST", "500").inc()
        raise HTTPException(status_code=500, detail="Internal server error")
