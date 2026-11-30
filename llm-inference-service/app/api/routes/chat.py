"""POST /v1/chat/completions - the main endpoint (OpenAI-compatible)."""

import uuid
from typing import AsyncIterator

from fastapi import APIRouter, Depends

from app.api.deps import get_service
from app.api.sse import sse_event, sse_response
from app.core.limits import Slot
from app.core.security import enforce_rate_limit
from app.engine.base import GenerationParams
from app.schemas.openai import (
    ChatChoice,
    ChatChunkChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    DeltaMessage,
    ErrorResponse,
    Usage,
)
from app.services.inference import InferenceService, now

router = APIRouter(prefix="/v1", tags=["inference"], dependencies=[Depends(enforce_rate_limit)])

_ERRORS = {code: {"model": ErrorResponse} for code in (400, 401, 404, 422, 429, 503, 504)}


@router.post("/chat/completions", response_model=ChatCompletionResponse, responses=_ERRORS)
async def chat_completions(
    body: ChatCompletionRequest, service: InferenceService = Depends(get_service)
):
    service.validate_model(body.model)
    params = service.build_params(body)
    prompt = service.chat_prompt(body.messages)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"

    if body.stream:
        slot = service.acquire_slot()  # fail fast with a real 503 before streaming starts
        return sse_response(_stream(service, prompt, params, slot, completion_id), slot)

    result = await service.generate(prompt, params, endpoint="chat")
    return ChatCompletionResponse(
        id=completion_id,
        model=service.model_name,
        choices=[
            ChatChoice(
                message=ChatMessage(role="assistant", content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
    )


async def _stream(
    service: InferenceService, prompt: str, params: GenerationParams, slot: Slot, completion_id: str
) -> AsyncIterator[str]:
    created = now()
    first = True
    async for chunk in service.stream(prompt, params, "chat", slot):
        usage = None
        if chunk.finish_reason:
            usage = Usage(
                prompt_tokens=chunk.prompt_tokens,
                completion_tokens=chunk.completion_tokens,
                total_tokens=chunk.prompt_tokens + chunk.completion_tokens,
            )
        yield sse_event(
            ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=service.model_name,
                choices=[
                    ChatChunkChoice(
                        delta=DeltaMessage(role="assistant" if first else None, content=chunk.text_delta),
                        finish_reason=chunk.finish_reason,
                    )
                ],
                usage=usage,
            )
        )
        first = False
