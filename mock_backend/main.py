import asyncio
import json
import logging
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("mock_backend")

app = FastAPI()

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body.get("prompt", "")
    stream = body.get("stream", False)
    
    # Simulate processing time
    await asyncio.sleep(0.5)

    if not stream:
        return {"choices": [{"text": f"Mock response for: {prompt}"}]}

    async def stream_generator():
        words = f"This is a streamed mock response for the prompt: {prompt}".split()
        for word in words:
            chunk = {"choices": [{"delta": {"content": word + " "}}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.1) # Simulate token generation time
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_generator(), media_type="text/event-stream")

@app.get("/health")
def health():
    return {"status": "ok"}
