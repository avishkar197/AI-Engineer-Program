"""Server-Sent Events helpers.

The stream format matches OpenAI's:
    data: {...chunk json...}\n\n
    data: {...chunk json...}\n\n
    data: [DONE]\n\n
"""

import json
import logging
from typing import AsyncIterator, Callable

from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from app.core.errors import APIError
from app.core.limits import Slot

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # stop nginx from buffering the stream
}


def sse_event(model: BaseModel) -> str:
    return f"data: {model.model_dump_json(exclude_none=True)}\n\n"


async def with_error_handling(events: AsyncIterator[str]) -> AsyncIterator[str]:
    """Once streaming has started, the HTTP status cannot change, so errors are
    sent as a final SSE event in the stream."""
    try:
        async for event in events:
            yield event
    except APIError as exc:
        yield f"data: {json.dumps(exc.to_dict())}\n\n"
    except Exception:
        logger.exception("stream failed")
        yield 'data: {"error": {"message": "Internal server error", "type": "server_error"}}\n\n'
    yield "data: [DONE]\n\n"


def sse_response(events: AsyncIterator[str], slot: Slot) -> StreamingResponse:
    # The background task releases the slot even if the generator never started.
    return StreamingResponse(
        with_error_handling(events),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
        background=BackgroundTask(slot.release),
    )
