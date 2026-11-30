from fastapi import Request

from app.core.errors import APIError
from app.services.inference import InferenceService


def get_service(request: Request) -> InferenceService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise APIError(503, "Model is not loaded yet.", "service_unavailable", "model_loading")
    return service
