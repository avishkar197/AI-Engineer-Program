"""Example clients for the service.

    python scripts/client_example.py

Two ways to call it:
  1. Plain HTTP with httpx (works from any language)
  2. The official OpenAI SDK (pip install openai), which works because the API is compatible
"""

import json
import os

import httpx

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000")
API_KEY = os.getenv("LLM_API_KEY", "dev-key-123")
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

payload = {
    "messages": [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What is PagedAttention?"},
    ],
    "max_tokens": 128,
}

print("=== 1) Non-streaming ===")
r = httpx.post(f"{BASE_URL}/v1/chat/completions", json=payload, headers=HEADERS, timeout=120)
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])
print("usage:", r.json()["usage"])

print("\n=== 2) Streaming (SSE) ===")
with httpx.stream("POST", f"{BASE_URL}/v1/chat/completions",
                  json={**payload, "stream": True}, headers=HEADERS, timeout=120) as resp:
    for line in resp.iter_lines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            print("\n[error]", chunk["error"]["message"])
            break
        print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)
print()

print("\n=== 3) OpenAI SDK ===")
try:
    from openai import OpenAI

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY)
    model = client.models.list().data[0].id
    resp = client.chat.completions.create(model=model, messages=payload["messages"], max_tokens=64)
    print(resp.choices[0].message.content)
except ImportError:
    print("(pip install openai to try this part)")
