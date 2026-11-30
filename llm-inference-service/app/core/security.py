"""Step 7 - Authentication with API keys (Bearer tokens).

Clients send:  Authorization: Bearer <api-key>

Keys are compared with hmac.compare_digest, which takes the same time whatever
the input, so attackers cannot guess a key from response timing. The raw key is
never logged; a short hash of it identifies the client in logs and rate limits.
"""

import hashlib
import hmac
from typing import Optional

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.errors import APIError

_bearer = HTTPBearer(auto_error=False)


async def require_api_key(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> str:
    """Return a stable, non-secret client identity, or raise 401."""
    valid_keys = request.app.state.settings.api_keys
    if not valid_keys:  # auth disabled (local dev)
        client = request.client.host if request.client else "unknown"
        return f"ip:{client}"

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise APIError(401, "Missing API key. Send 'Authorization: Bearer <key>'.",
                       "authentication_error", "missing_api_key",
                       headers={"WWW-Authenticate": "Bearer"})

    token = credentials.credentials
    if not any(hmac.compare_digest(token.encode(), key.encode()) for key in valid_keys):
        raise APIError(401, "Invalid API key.", "authentication_error", "invalid_api_key",
                       headers={"WWW-Authenticate": "Bearer"})

    return "key:" + hashlib.sha256(token.encode()).hexdigest()[:12]


async def enforce_rate_limit(request: Request, identity: str = Depends(require_api_key)) -> str:
    request.app.state.rate_limiter.check(identity)
    return identity
