"""Step 6 - Service layer: the business logic between the HTTP routes and the engine.

Its jobs:
  * check that the requested model matches the one being served
  * apply server-side limits (max_tokens) and default values
  * admission control (concurrency slots)
  * enforce the request timeout
  * convert engine exceptions into API errors
  * record metrics (latency, TTFT, tokens)

The routes stay thin; they only translate between HTTP and this service.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional

from app.core.config import Settings
from app.core.errors import APIError
from app.core.limits import ConcurrencyLimiter, Slot
from app.core.logging import log_extra, request_id_ctx
from app.engine.base import GenerationChunk, GenerationParams, InferenceEngine
from app.observability.metrics import (
    COMPLETION_TOKENS,
    LATENCY,
    PROMPT_TOKENS,
    REQUESTS,
    TTFT,
)
from app.schemas.openai import ChatMessage, SamplingOptions

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    text: str
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int


class InferenceService:
    def __init__(self, engine: InferenceEngine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings
        self._limiter = ConcurrencyLimiter(settings.max_concurrent_requests)

    @property
    def model_name(self) -> str:
        return self._settings.public_model_name

    @property
    def engine(self) -> InferenceEngine:
        return self._engine

    # ------------------------------------------------------------ preparation
    def validate_model(self, requested: Optional[str]) -> None:
        if requested and requested != self.model_name:
            raise APIError(404, f"Model '{requested}' not found. Available: '{self.model_name}'.",
                           "invalid_request_error", "model_not_found")

    def build_params(self, req: SamplingOptions) -> GenerationParams:
        max_tokens = req.max_tokens or self._settings.default_max_tokens
        if max_tokens > self._settings.max_tokens_limit:
            raise APIError(400, f"max_tokens must be <= {self._settings.max_tokens_limit}.",
                           "invalid_request_error", "max_tokens_exceeded")
        return GenerationParams(
            max_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            presence_penalty=req.presence_penalty,
            frequency_penalty=req.frequency_penalty,
            stop=req.stop,
            seed=req.seed,
        )

    def chat_prompt(self, messages: List[ChatMessage]) -> str:
        return self._engine.build_chat_prompt([m.model_dump() for m in messages])

    def acquire_slot(self) -> Slot:
        return self._limiter.acquire()

    # ------------------------------------------------------------ generation
    async def generate(self, prompt: str, params: GenerationParams, endpoint: str) -> GenerationResult:
        """Non-streaming: run to completion and return the full text."""
        slot = self.acquire_slot()
        parts: List[str] = []
        last: Optional[GenerationChunk] = None
        async for chunk in self.stream(prompt, params, endpoint, slot):
            parts.append(chunk.text_delta)
            last = chunk
        return GenerationResult(
            text="".join(parts),
            finish_reason=last.finish_reason if last else "stop",
            prompt_tokens=last.prompt_tokens if last else 0,
            completion_tokens=last.completion_tokens if last else 0,
        )

    async def stream(
        self, prompt: str, params: GenerationParams, endpoint: str, slot: Slot
    ) -> AsyncIterator[GenerationChunk]:
        """Streaming: yield chunks and enforce one deadline for the whole request.

        The slot is always released when this generator finishes, whether it
        completes, fails, times out or is cancelled."""
        # vLLM needs a unique id per generation; the client-supplied request id may repeat.
        engine_request_id = f"{request_id_ctx.get()}-{uuid.uuid4().hex[:8]}"
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = start + self._settings.request_timeout_seconds
        status = "error"
        last: Optional[GenerationChunk] = None

        source = self._engine.generate_stream(prompt, params, engine_request_id).__aiter__()
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                try:
                    chunk = await asyncio.wait_for(source.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                if last is None:
                    TTFT.labels(endpoint).observe(loop.time() - start)
                last = chunk
                yield chunk
            status = "ok"
        except asyncio.TimeoutError:
            status = "timeout"
            raise APIError(504, f"Generation exceeded {self._settings.request_timeout_seconds}s timeout.",
                           "timeout_error", "generation_timeout")
        except ValueError as exc:  # vLLM raises ValueError for e.g. prompt longer than context
            status = "bad_request"
            raise APIError(400, str(exc), "invalid_request_error", "invalid_prompt")
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"  # client disconnected
            raise
        finally:
            await source.aclose()
            slot.release()
            elapsed = loop.time() - start
            REQUESTS.labels(endpoint, status).inc()
            LATENCY.labels(endpoint).observe(elapsed)
            if last is not None:
                PROMPT_TOKENS.labels(endpoint).inc(last.prompt_tokens)
                COMPLETION_TOKENS.labels(endpoint).inc(last.completion_tokens)
            logger.info(
                "generation finished",
                extra=log_extra(
                    endpoint=endpoint,
                    status=status,
                    latency_s=round(elapsed, 3),
                    prompt_tokens=last.prompt_tokens if last else 0,
                    completion_tokens=last.completion_tokens if last else 0,
                ),
            )


def now() -> int:
    return int(time.time())
