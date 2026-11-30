# Step 10 - Container image.
# The official vLLM image already contains CUDA, PyTorch and vLLM, built to work together.
# Pin a specific tag (for example vllm/vllm-openai:v0.x.y) in production.
FROM vllm/vllm-openai:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLM_ENGINE_BACKEND=vllm \
    HF_HOME=/models/hf-cache

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health/ready').status==200 else 1)"

# One worker per GPU (each worker would load its own copy of the model).
# --timeout-graceful-shutdown lets in-flight generations finish on SIGTERM.
ENTRYPOINT ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
            "--workers", "1", "--no-access-log", "--timeout-graceful-shutdown", "30"]
