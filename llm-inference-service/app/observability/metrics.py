"""Step 8 - Prometheus metrics.

These are the numbers you watch for an LLM service:
  * request count and status (error rate)
  * end-to-end latency
  * time to first token (TTFT), the latency users notice most when streaming
  * tokens in and out (throughput and cost)
  * requests in flight (saturation)
"""

from prometheus_client import Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)

REQUESTS = Counter(
    "llm_requests_total", "Inference requests by endpoint and outcome", ["endpoint", "status"]
)
LATENCY = Histogram(
    "llm_request_duration_seconds", "End-to-end generation latency", ["endpoint"],
    buckets=_LATENCY_BUCKETS,
)
TTFT = Histogram(
    "llm_time_to_first_token_seconds", "Time until the first token is produced", ["endpoint"],
    buckets=_LATENCY_BUCKETS,
)
PROMPT_TOKENS = Counter("llm_prompt_tokens_total", "Prompt tokens processed", ["endpoint"])
COMPLETION_TOKENS = Counter("llm_completion_tokens_total", "Completion tokens generated", ["endpoint"])
IN_FLIGHT = Gauge("llm_requests_in_flight", "Generations currently running")
