"""Step 6 - Engine abstraction.

The rest of the app only talks to this interface and never imports vLLM. That
gives us:
  * a MockEngine for laptops, CI and tests (no GPU needed)
  * a VLLMEngine for production
  * the option to add another backend later (TensorRT-LLM, SGLang, ...) without
    touching the API layer.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Dict, List, Optional


@dataclass
class GenerationParams:
    max_tokens: int
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = -1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: Optional[List[str]] = None
    seed: Optional[int] = None


@dataclass
class GenerationChunk:
    """One streaming step: the newly generated text plus running token counts."""

    text_delta: str
    finish_reason: Optional[str]  # None until the final chunk
    prompt_tokens: int
    completion_tokens: int


class InferenceEngine(ABC):
    @abstractmethod
    async def start(self) -> None:
        """Load the model. Called once at startup."""

    @abstractmethod
    async def stop(self) -> None:
        """Release GPU memory and background workers. Called once at shutdown."""

    @abstractmethod
    async def check_health(self) -> bool:
        """True if the engine can serve requests (used by the readiness probe)."""

    @abstractmethod
    def generate_stream(
        self, prompt: str, params: GenerationParams, request_id: str
    ) -> AsyncIterator[GenerationChunk]:
        """Yield chunks as tokens are produced. If the consumer stops early
        (client disconnect or timeout), the engine must cancel the request."""

    def build_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Turn chat messages into one prompt string. Real engines override this
        to use the model's own chat template."""
        lines = [f"<|{m['role']}|>\n{m['content']}" for m in messages]
        return "\n".join(lines) + "\n<|assistant|>\n"
