"""Step 9 - Application factory and lifecycle.

create_app() builds the app. The lifespan handler:
  * startup:  load the model once, before any request is accepted
  * shutdown: free the GPU and engine workers cleanly

Run it with ONE uvicorn worker per GPU. Each worker process would load its own
copy of the model. To get more throughput, run more replicas instead.
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, completions, health, models
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.limits import RateLimiter
from app.core.logging import log_extra, setup_logging
from app.engine.factory import create_engine
from app.middleware.request_context import RequestContextMiddleware
from app.services.inference import InferenceService

logger = logging.getLogger(__name__)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("starting", extra=log_extra(backend=settings.engine_backend, model=settings.model_id))
        engine = create_engine(settings)
        await engine.start()
        app.state.engine = engine
        app.state.service = InferenceService(engine, settings)
        logger.info("ready to serve")
        try:
            yield
        finally:
            logger.info("shutting down")
            app.state.service = None
            await engine.stop()

    is_prod = settings.environment == "prod"
    app = FastAPI(
        title="LLM Inference Service",
        version="1.0.0",
        description="Production-ready, OpenAI-compatible LLM inference API powered by vLLM.",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None,
        openapi_url=None if is_prod else "/openapi.json",
    )
    app.state.settings = settings
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute)

    # Middleware: the one added last runs first, so request context is outermost.
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(chat.router)
    app.include_router(completions.router)
    return app


app = create_app()
