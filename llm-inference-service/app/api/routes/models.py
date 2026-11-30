"""GET /v1/models - lists the served model (the OpenAI SDKs call this)."""

from fastapi import APIRouter, Depends

from app.api.deps import get_service
from app.core.security import require_api_key
from app.schemas.openai import ModelCard, ModelList
from app.services.inference import InferenceService

router = APIRouter(prefix="/v1", tags=["models"], dependencies=[Depends(require_api_key)])


@router.get("/models", response_model=ModelList)
async def list_models(service: InferenceService = Depends(get_service)) -> ModelList:
    return ModelList(data=[ModelCard(id=service.model_name)])
