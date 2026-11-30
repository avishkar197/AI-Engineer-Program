"""Step 6 - The real engine: vLLM's AsyncLLMEngine.

Why vLLM:
  * PagedAttention stores the KV cache in pages, like virtual memory, so far
    less GPU memory is wasted and many more requests fit at once.
  * Continuous batching adds new requests to the running batch at every step,
    so the GPU is not left waiting for a whole batch to finish.
  * The async engine lets many requests share one model inside a single asyncio
    event loop, which fits FastAPI.

vLLM is imported only inside start(), so this module can be imported on machines
without vLLM installed (Windows, CI).
"""

import asyncio
import logging
from typing import AsyncIterator, Dict, List

from app.core.config import Settings
from app.core.logging import log_extra
from app.engine.base import GenerationChunk, GenerationParams, InferenceEngine

logger = logging.getLogger(__name__)


class VLLMEngine(InferenceEngine):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engine = None
        self._tokenizer = None

    async def start(self) -> None:
        try:
            from vllm import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "vLLM is not installed. Install requirements-vllm.txt on a Linux GPU host, "
                "or set LLM_ENGINE_BACKEND=mock."
            ) from exc

        s = self._settings
        args = AsyncEngineArgs(
            model=s.model_id,
            served_model_name=s.public_model_name,
            tensor_parallel_size=s.tensor_parallel_size,
            gpu_memory_utilization=s.gpu_memory_utilization,
            max_model_len=s.max_model_len,
            dtype=s.dtype,
            trust_remote_code=s.trust_remote_code,
        )
        logger.info("loading model", extra=log_extra(model=s.model_id, tp=s.tensor_parallel_size))
        # Loading weights takes a while; run it in a thread so the event loop is not blocked.
        self._engine = await asyncio.to_thread(AsyncLLMEngine.from_engine_args, args)

        from transformers import AutoTokenizer

        self._tokenizer = await asyncio.to_thread(
            AutoTokenizer.from_pretrained, s.model_id, trust_remote_code=s.trust_remote_code
        )
        logger.info("model loaded", extra=log_extra(model=s.model_id))

    async def stop(self) -> None:
        if self._engine is not None and hasattr(self._engine, "shutdown"):
            self._engine.shutdown()
        self._engine = None

    async def check_health(self) -> bool:
        if self._engine is None or getattr(self._engine, "errored", False):
            return False
        try:
            await self._engine.check_health()
            return True
        except Exception:
            logger.exception("engine health check failed")
            return False

    def build_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Use the model's own chat template (Llama, Qwen and Mistral each use different special tokens)."""
        if self._tokenizer is not None and getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return super().build_chat_prompt(messages)

    async def generate_stream(
        self, prompt: str, params: GenerationParams, request_id: str
    ) -> AsyncIterator[GenerationChunk]:
        from vllm import SamplingParams

        sampling = SamplingParams(
            n=1,
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            presence_penalty=params.presence_penalty,
            frequency_penalty=params.frequency_penalty,
            stop=params.stop,
            seed=params.seed,
        )

        sent_chars = 0
        finished = False
        try:
            # vLLM yields cumulative output, so we slice off only the new text.
            async for output in self._engine.generate(prompt, sampling, request_id):
                completion = output.outputs[0]
                delta = completion.text[sent_chars:]
                sent_chars = len(completion.text)
                finished = output.finished
                yield GenerationChunk(
                    text_delta=delta,
                    finish_reason=completion.finish_reason if output.finished else None,
                    prompt_tokens=len(output.prompt_token_ids or []),
                    completion_tokens=len(completion.token_ids),
                )
        finally:
            # Client went away / timeout / error -> stop wasting GPU time on this request.
            if not finished and self._engine is not None:
                await self._engine.abort(request_id)
