from app.core.config import Settings
from app.engine.base import InferenceEngine


def create_engine(settings: Settings) -> InferenceEngine:
    if settings.engine_backend == "vllm":
        from app.engine.vllm_engine import VLLMEngine

        return VLLMEngine(settings)

    from app.engine.mock_engine import MockEngine

    return MockEngine(settings.public_model_name, settings.mock_token_delay_ms)
