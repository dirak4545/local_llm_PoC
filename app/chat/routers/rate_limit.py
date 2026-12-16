"""클라이언트별 분당 요청 제한. uvicorn 워커 1개를 전제로 메모리에 센다 (설계 8.3절)."""
from __future__ import annotations

import time
from collections import deque

from fastapi import Request

from app.core.config import settings

WINDOW_SECONDS = 60
_LOCAL_PROXIES = {"127.0.0.1", "::1"}


class RateLimiter:
    def __init__(self, limit: int, clock=time.monotonic) -> None:
        self.limit = limit
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def retry_after(self, key: str) -> int:
        """허용하면 요청을 기록하고 0, 초과하면 다시 시도할 때까지의 초를 반환한다."""
        now = self._clock()
        # 지난 기록만 남은 클라이언트를 지워 메모리가 계속 늘지 않게 한다.
        for other in [k for k, v in self._hits.items() if v[-1] <= now - WINDOW_SECONDS]:
            del self._hits[other]
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - WINDOW_SECONDS:
            hits.popleft()
        if len(hits) >= self.limit:
            return max(1, int(hits[0] + WINDOW_SECONDS - now) + 1)
        hits.append(now)
        return 0


def client_key(request: Request) -> str:
    """`CF-Connecting-IP`는 로컬 프록시(Caddy)가 넘긴 경우에만 믿는다."""
    host = request.client.host if request.client else "unknown"
    if host in _LOCAL_PROXIES:
        return request.headers.get("cf-connecting-ip") or host
    return host


_limiter = RateLimiter(settings.rate_limit_per_minute)


def get_rate_limiter() -> RateLimiter:
    return _limiter
