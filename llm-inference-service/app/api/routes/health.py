"""Step 8 - Health probes and the metrics endpoint.

* /health/live  - "is the process alive?"  If it fails, Kubernetes restarts the pod.
* /health/ready - "can it serve traffic right now?"  If it fails, the load balancer
                  stops sending requests (for example while the model is loading
                  or after the engine crashed).
* /metrics      - Prometheus scrape endpoint.
"""

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["ops"])


@router.get("/health/live")
async def liveness() -> dict:
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if engine is None or not await engine.check_health():
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return {"status": "ready", "model": request.app.state.settings.public_model_name}


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
