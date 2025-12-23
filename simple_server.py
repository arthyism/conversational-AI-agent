"""
OpenAI-compatible Chat Completions server
Gemini 1.5 Pro backend
ElevenLabs Agent compatible (including streaming)
"""

import os
import time
import json
import asyncio
from typing import List, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# --------------------
# Setup
# --------------------

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set")

GEMINI_MODEL = "gemini-flash-latest"

app = FastAPI()


# --------------------
# OpenAI-compatible models
# --------------------

class Message(BaseModel):
    role: str  # system | user | assistant
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False


# --------------------
# Helpers
# --------------------

def openai_to_gemini(messages: List[Message]):
    """
    Convert OpenAI chat format to Gemini contents format
    """
    contents = []
    for msg in messages:
        if msg.role == "assistant":
            role = "model"
        else:
            role = "user"

        contents.append({
            "role": role,
            "parts": [{"text": msg.content}]
        })
    return contents


async def call_gemini(contents, temperature, max_tokens):
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/"
        f"models/{GEMINI_MODEL}:generateContent"
        f"?key={GEMINI_API_KEY}"
    )
    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return "I'm having trouble responding right now."


# --------------------
# Streaming response (VERY IMPORTANT)
# --------------------

import re

async def stream_response(text: str):
    sentences = re.split(r'([.!?])', text)

    buffer = ""
    
    for part in sentences:
        buffer += part

        # When we hit sentence-ending punctuation, flush
        if part in ".!?":
            yield f"data: {json.dumps({'choices':[{'delta':{'content': buffer}}]})}\n\n"
            buffer = ""
            await asyncio.sleep(0.15)  # <-- intentional pause (VERY IMPORTANT)

    if buffer.strip():
        yield f"data: {json.dumps({'choices':[{'delta':{'content': buffer}}]})}\n\n"

    yield "data: [DONE]\n\n"



# --------------------
# Routes
# --------------------

@app.get("/")
def health():
    return {"status": "ok", "backend": "gemini", "compatible": "openai"}

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    contents = openai_to_gemini(req.messages)

    # Add system personality if missing
    if req.messages and req.messages[0].role != "system":
        contents.insert(0, {
            "role": "user",
            "parts": [{
                "text": (
                    "You think out loud. "
                    "You allow interruptions. "
                    "You speak naturally and admit uncertainty."
                )
            }]
        })

    ai_text = await call_gemini(
        contents,
        req.temperature,
        req.max_tokens
    )

    if req.stream:
        return StreamingResponse(
            stream_response(ai_text),
            media_type="text/event-stream"
        )

    # Non-streaming fallback
    return JSONResponse({
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": ai_text
            },
            "finish_reason": "stop"
        }]
    })


# Alias for ElevenLabs (they sometimes call without /v1)
@app.post("/chat/completions")
async def chat_completions_alias(req: ChatCompletionRequest):
    return await chat_completions(req)


# --------------------
# Run locally
# --------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
