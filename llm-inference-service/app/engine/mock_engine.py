"""A fake engine that streams a fixed reply word by word.

It behaves like a real engine (async streaming, token counts, max_tokens, stop
sequences) but needs no GPU, so you can build and test the whole API on Windows.
"""

import asyncio
from typing import AsyncIterator

from app.engine.base import GenerationChunk, GenerationParams, InferenceEngine


class MockEngine(InferenceEngine):
    def __init__(self, model_name: str, token_delay_ms: int = 20) -> None:
        self.model_name = model_name
        self._delay = token_delay_ms / 1000
        self._ready = False

    async def start(self) -> None:
        self._ready = True

    async def stop(self) -> None:
        self._ready = False

    async def check_health(self) -> bool:
        return self._ready

    async def generate_stream(
        self, prompt: str, params: GenerationParams, request_id: str
    ) -> AsyncIterator[GenerationChunk]:
        prompt_tokens = len(prompt.split())
        reply = (
            f"This is a mock response from {self.model_name}. "
            f"Your prompt contained {prompt_tokens} words. "
            "Set LLM_ENGINE_BACKEND=vllm on a GPU machine to get real model output."
        )
        words = reply.split(" ")
        truncated = len(words) > params.max_tokens
        words = words[: params.max_tokens]

        text_so_far = ""
        for i, word in enumerate(words):
            if self._delay:
                await asyncio.sleep(self._delay)
            delta = word if i == 0 else " " + word
            candidate = text_so_far + delta

            # Honour stop sequences like a real engine would.
            for stop in params.stop or []:
                idx = candidate.find(stop)
                if idx != -1:
                    yield GenerationChunk(candidate[len(text_so_far):idx], "stop", prompt_tokens, i + 1)
                    return

            text_so_far = candidate
            is_last = i == len(words) - 1
            finish = ("length" if truncated else "stop") if is_last else None
            yield GenerationChunk(delta, finish, prompt_tokens, i + 1)
