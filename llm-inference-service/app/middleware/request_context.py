"""Step 3 - Request context middleware.

For every HTTP request it:
  1. Reuses the incoming X-Request-ID header if it is valid, or creates a new id.
  2. Stores the id in a ContextVar so every log line includes it.
  3. Adds the id to the response headers, so a client can quote it in a bug report.
  4. Writes one access-log line with the method, path, status and duration.

It is written as plain ASGI middleware, not BaseHTTPMiddleware, so it does not
interfere with streaming responses.
"""

import logging
import re
import time
import uuid

from app.core.logging import log_extra, request_id_ctx

logger = logging.getLogger("app.access")
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class RequestContextMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_ctx.set(request_id)

        start = time.perf_counter()
        status_code = 500

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message["headers"] = list(message.get("headers", [])) + [
                    (b"x-request-id", request_id.encode())
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            logger.info(
                "request",
                extra=log_extra(
                    method=scope.get("method"),
                    path=scope.get("path"),
                    status=status_code,
                    duration_ms=round((time.perf_counter() - start) * 1000, 1),
                ),
            )
            request_id_ctx.reset(token)
