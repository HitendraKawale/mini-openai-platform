import asyncio
import math
import time
from collections import defaultdict, deque

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import settings

EXEMPT_PATHS = {"/health", "/metrics"}


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window limit per API key (per client IP when no key is sent)."""

    def __init__(self, app):
        super().__init__(app)
        self.requests: dict[str, deque[float]] = defaultdict(deque)
        self.lock = asyncio.Lock()

    async def dispatch(self, request: Request, call_next):
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        now = time.monotonic()
        window = settings.RATE_LIMIT_WINDOW_SECONDS

        async with self.lock:
            bucket = self.requests[self._identifier(request)]
            while bucket and bucket[0] <= now - window:
                bucket.popleft()

            if len(bucket) >= settings.RATE_LIMIT_REQUESTS:
                retry_after = max(1, math.ceil(bucket[0] + window - now))
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": f"Rate limit exceeded. Retry in {retry_after} seconds."},
                )
            bucket.append(now)

        return await call_next(request)

    @staticmethod
    def _identifier(request: Request) -> str:
        auth_header = request.headers.get("authorization", "")
        token = auth_header.removeprefix("Bearer ").strip()
        if auth_header.startswith("Bearer ") and token:
            return f"token:{token}"
        return f"ip:{request.client.host if request.client else 'unknown'}"
