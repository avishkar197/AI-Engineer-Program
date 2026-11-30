# LLM Inference Service (FastAPI + Pydantic + vLLM)

This service runs an open-source LLM behind a production-ready HTTP API that
works with OpenAI clients.

```
            ┌───────────────────────────── FastAPI process (1 per GPU) ─────────────────────────────┐
 Client ──► │ RequestContext MW ─► Auth ─► Rate limit ─► Pydantic validation ─► Route ─► Service ─► Engine │ ──► GPU
 (curl,     │  (request id, logs)  (401)    (429)          (422)                  │   (limits,    (vLLM)  │
  OpenAI    │                                                                     │   timeout,            │
  SDK)      │ ◄──────────── JSON response  or  SSE token stream ◄─────────────────┘   metrics)            │
            └───────────────────────────────────────────────────────────────────────────────────────────────┘
                 /health/live   /health/ready   /metrics (Prometheus)
```

---

## Project structure

```
llm-inference-service/
├── app/
│   ├── main.py                    # Step 9  - app factory, lifespan (load/unload model)
│   ├── core/
│   │   ├── config.py              # Step 2  - typed settings from env vars
│   │   ├── logging.py             # Step 3  - JSON logs + request-id context
│   │   ├── errors.py              # Step 4  - one error format everywhere
│   │   ├── security.py            # Step 7  - API-key auth (+ rate-limit dependency)
│   │   └── limits.py              # Step 7  - rate limiter + concurrency limiter
│   ├── middleware/
│   │   └── request_context.py     # Step 3  - request id, access log
│   ├── schemas/
│   │   └── openai.py              # Step 5  - Pydantic request/response models
│   ├── engine/
│   │   ├── base.py                # Step 6  - engine interface
│   │   ├── vllm_engine.py         # Step 6  - real engine (GPU)
│   │   ├── mock_engine.py         # Step 6  - fake engine (no GPU, for dev/tests)
│   │   └── factory.py
│   ├── services/
│   │   └── inference.py           # Step 6  - business logic (limits, timeout, metrics)
│   ├── api/
│   │   ├── deps.py, sse.py        # dependency helpers, SSE streaming helpers
│   │   └── routes/                # Step 8  - chat, completions, models, health
│   └── observability/
│       └── metrics.py             # Step 8  - Prometheus metrics
├── tests/test_api.py              # Step 11 - 22 tests, run on the mock engine
├── scripts/client_example.py      # httpx + OpenAI SDK examples
├── Dockerfile, docker-compose.yml # Step 10 - deployment
├── requirements*.txt, .env.example
```

---

## The build, step by step

### Step 1: Pick the stack and know what each part does
| Piece | Role |
|---|---|
| **vLLM** | Runs the model on the GPU. PagedAttention and continuous batching give much higher throughput than plain HuggingFace `generate()`. |
| **FastAPI** | Async HTTP framework. It suits LLMs because a single process can hold thousands of open streaming connections. |
| **Pydantic** | Validates every request and serializes every response, and settings are typed. |
| **Uvicorn** | ASGI server that runs FastAPI. |
| **Prometheus client** | Exposes metrics. |

Design rule: **layers**. Routes (HTTP) → Service (business rules) → Engine (model).
Each layer can be changed or tested on its own.

### Step 2: Configuration ([app/core/config.py](app/core/config.py))
* `Settings(BaseSettings)` reads `LLM_*` env vars or a `.env` file, and checks types and ranges at startup.
* A wrong config (for example `LLM_GPU_MEMORY_UTILIZATION=1.5`) stops the service at boot instead of failing later during a request.
* The same Docker image runs in every environment; only the env vars change.

### Step 3: Logging and request tracing ([logging.py](app/core/logging.py), [request_context.py](app/middleware/request_context.py))
* Every request gets an `X-Request-ID`. The client's id is reused if it sends one; otherwise a new one is created. The id is stored in a `ContextVar`.
* Every log line is JSON and includes the `request_id`, so you can trace one request through all the logs.
* The middleware is plain ASGI because `BaseHTTPMiddleware` can interfere with streaming.

### Step 4: One error format ([app/core/errors.py](app/core/errors.py))
All failures (validation 422, auth 401, 404, 429, 503, 504, crashes 500) return
`{"error": {"message", "type", "code"}}`, the same shape OpenAI uses, so SDKs parse them correctly.

### Step 5: The API contract ([app/schemas/openai.py](app/schemas/openai.py))
* The request and response models copy the OpenAI API, so **the `openai` SDK, LangChain and LlamaIndex work unchanged**.
* Validation runs before the GPU is touched: `temperature` must be in 0–2, `top_p` in (0, 1], at most 4 stop sequences, `role` must be system, user or assistant, and message size is capped.

### Step 6: The engine and service layers ([engine/](app/engine/), [services/inference.py](app/services/inference.py))
* `InferenceEngine` is the interface. `VLLMEngine` and `MockEngine` implement it.
* `VLLMEngine`:
  * builds the `AsyncLLMEngine` from `AsyncEngineArgs` (model, GPUs, memory, context length)
  * uses the **model's own chat template** (`tokenizer.apply_chat_template`). Llama, Qwen and Mistral each format prompts differently.
  * streams tokens: vLLM returns cumulative text, and we send only the new part
  * **aborts the request in vLLM** if the client disconnects or the request times out, so no GPU time is wasted
* `InferenceService` handles:
  * the model-name check
  * the server-side `max_tokens` cap
  * a concurrency slot per request
  * **one deadline for the whole request**
  * converting engine errors into API errors
  * metrics

### Step 7: Protect the service ([security.py](app/core/security.py), [limits.py](app/core/limits.py))
1. **Authentication**: `Authorization: Bearer <key>`, compared in constant time. Raw keys are never logged.
2. **Rate limiting**: a token bucket per key. Over the limit, the client gets `429` with a `Retry-After` header.
3. **Load shedding**: when `max_concurrent_requests` generations are running, new requests get `503` at once. This beats queueing until every request times out.
4. **Timeouts**: `504` when `request_timeout_seconds` is exceeded, and the GPU work is cancelled.

### Step 8: Endpoints and observability ([routes/](app/api/routes/), [metrics.py](app/observability/metrics.py))
| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat. `"stream": true` streams tokens as Server-Sent Events (SSE). |
| `POST /v1/completions` | Raw prompt completion |
| `GET /v1/models` | Lists the served model |
| `GET /health/live` | Liveness probe (process alive) |
| `GET /health/ready` | Readiness probe (model loaded and engine healthy) |
| `GET /metrics` | Prometheus metrics: requests, latency, **TTFT**, tokens, requests in flight |
| `GET /docs` | Swagger UI (turned off when `LLM_ENVIRONMENT=prod`) |

Streaming note: once a stream has started, the HTTP status is already 200. Errors in the middle of a stream are sent as a final `data: {"error": ...}` event, followed by `data: [DONE]`.

### Step 9: App lifecycle ([app/main.py](app/main.py))
* `lifespan` loads the model **once** at startup and releases the GPU on shutdown.
* `create_app(settings)` is a factory, so tests can build apps with different settings.
* Run **1 worker per GPU**, because each worker would load its own copy of the model. For more throughput, add replicas behind a load balancer.

### Step 10: Containerize ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml))
* The base image is `vllm/vllm-openai`, so CUDA, PyTorch and vLLM versions already match.
* A HF cache volume keeps model weights between restarts, and `ipc: host` gives vLLM the shared memory it needs.
* The healthcheck calls `/health/ready`. `--timeout-graceful-shutdown` lets in-flight requests finish when the container is stopped.

### Step 11: Test ([tests/test_api.py](tests/test_api.py))
22 tests run on the mock engine (no GPU needed). They cover:
* health, request id and metrics
* auth (401)
* chat, streaming, completions and models
* stop sequences and `max_tokens`
* validation (422), the `max_tokens` cap (400) and unknown model (404)
* rate limit (429), load shedding (503) and timeout (504)

---

## How to run

### A) Local dev on Windows (mock engine, no GPU)
```powershell
cd llm-inference-service
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env

pytest                                   # run the tests
uvicorn app.main:app --reload --port 8000   # start the API
```
Open http://localhost:8000/docs and click **Authorize** with key `dev-key-123`.

### B) Real model on a GPU (Linux or WSL2)
```bash
pip install -r requirements-vllm.txt
export LLM_ENGINE_BACKEND=vllm LLM_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct LLM_API_KEYS=dev-key-123
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### C) Docker (Windows via Docker Desktop + WSL2 + an NVIDIA GPU)
```bash
docker compose up --build
```

### Call it
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key-123" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-key-123")
print(client.chat.completions.create(model="qwen2.5-0.5b",
      messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```
Or run `python scripts/client_example.py`.

---

## Going further (next steps for real production)
* **Several replicas**: move the rate limiter to Redis and put nginx, Envoy or a Kubernetes Ingress in front.
* **Kubernetes**: use one GPU per pod, a `startupProbe` with a long timeout (model loading can take minutes), `readinessProbe` → `/health/ready`, and `livenessProbe` → `/health/live`.
* **Autoscaling**: scale on `llm_requests_in_flight` or TTFT p95, not on CPU.
* **Security**: terminate TLS at the proxy, keep keys in a secrets manager, and add per-key quotas on tokens as well as requests.
* **Load testing**: use `locust` or `k6` to find the right `max_concurrent_requests` for your GPU and model.
* **Features**: tool calling, JSON mode (vLLM guided decoding), embeddings endpoint, LoRA adapters.
