import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

API_KEY = "test-key"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


def make_settings(**overrides) -> Settings:
    base = dict(
        engine_backend="mock",
        served_model_name="test-model",
        api_keys=[API_KEY],
        rate_limit_per_minute=1000,
        mock_token_delay_ms=0,
        log_level="WARNING",
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def client():
    # Using TestClient as a context manager runs the lifespan, so the engine starts.
    with TestClient(create_app(make_settings())) as c:
        yield c


@pytest.fixture
def client_factory():
    clients = []

    def _make(**overrides) -> TestClient:
        c = TestClient(create_app(make_settings(**overrides)))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)
