from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request

from cfaudit_framework.config.logging_config import get_logger
from cfaudit_framework.config.settings import Settings


logger = get_logger("cfaudit")


@dataclass
class RateLimiter:
    requests_per_minute: int
    buckets: dict[str, deque[float]]

    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.buckets = defaultdict(deque)

    def check(self, key: str):
        now = time.time()
        window_start = now - 60.0
        q = self.buckets[key]
        while q and q[0] < window_start:
            q.popleft()
        if len(q) >= self.requests_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        q.append(now)


_rate_limiter: RateLimiter | None = None


def init_rate_limiter(settings: Settings):
    global _rate_limiter
    if settings.rate_limit.enabled:
        _rate_limiter = RateLimiter(requests_per_minute=settings.rate_limit.requests_per_minute)
        logger.info("Rate limiting enabled: %s req/min", settings.rate_limit.requests_per_minute)
    else:
        _rate_limiter = None


def require_api_key(settings: Settings):
    async def _dep(request: Request):
        if not settings.security.api_key:
            return
        presented = request.headers.get("x-api-key")
        if presented != settings.security.api_key:
            raise HTTPException(status_code=401, detail="Unauthorized")

    return Depends(_dep)


async def rate_limit_dependency(request: Request):
    if _rate_limiter is None:
        return
    client_host = request.client.host if request.client else "unknown"
    _rate_limiter.check(client_host)
