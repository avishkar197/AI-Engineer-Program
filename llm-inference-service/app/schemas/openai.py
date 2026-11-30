"""Step 5 - API contract (Pydantic schemas).

The request and response shapes follow the OpenAI API, so the official `openai`
Python/JS SDKs, LangChain, LlamaIndex and other tools work with this service
unchanged. Only base_url needs to change.

Pydantic checks every field (types, ranges, lengths) before our code runs, so a
bad request never reaches the GPU.
"""

import time
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ------------------------------------------------------------------ requests
class SamplingOptions(BaseModel):
    """Sampling parameters shared by /chat/completions and /completions."""

    model_config = ConfigDict(extra="ignore")  # ignore unknown OpenAI fields gracefully

    model: Optional[str] = Field(None, description="Model name; defaults to the served model.")
    max_tokens: Optional[int] = Field(None, ge=1, description="Max tokens to generate.")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(-1, ge=-1, description="-1 disables top-k.")
    presence_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    stream: bool = False

    @field_validator("stop")
    @classmethod
    def _normalize_stop(cls, v):
        if v is None:
            return None
        stops = [v] if isinstance(v, str) else v
        if len(stops) > 4:
            raise ValueError("at most 4 stop sequences are allowed")
        if any(not s for s in stops):
            raise ValueError("stop sequences must be non-empty")
        return stops


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., max_length=200_000)


class ChatCompletionRequest(SamplingOptions):
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=256)

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Explain vLLM in one sentence."},
                ],
                "max_tokens": 128,
                "temperature": 0.7,
                "stream": False,
            }
        },
    )


class CompletionRequest(SamplingOptions):
    prompt: str = Field(..., min_length=1, max_length=200_000)


# ------------------------------------------------------------------ responses
FinishReason = Optional[Literal["stop", "length", "abort"]]


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: FinishReason = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatChoice]
    usage: Usage


class DeltaMessage(BaseModel):
    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None


class ChatChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: FinishReason = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChatChunkChoice]
    usage: Optional[Usage] = None


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: FinishReason = None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: Optional[Usage] = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "llm-inference-service"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelCard]


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
