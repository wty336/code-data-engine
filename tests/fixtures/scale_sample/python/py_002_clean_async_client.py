"""Minimal retrying HTTP client used by the ingestion sidecar."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import httpx

LOGGER = logging.getLogger(__name__)


@dataclass
class RetryPolicy:
    """Exponential backoff configuration."""

    attempts: int = 5
    base_delay: float = 0.5
    max_delay: float = 8.0
    retry_status: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def delay_for(self, attempt: int) -> float:
        """Return the backoff delay for a zero based attempt index."""
        return min(self.base_delay * (2 ** attempt), self.max_delay)


async def fetch_text(
    client: httpx.AsyncClient,
    url: str,
    policy: RetryPolicy | None = None,
) -> str:
    """Fetch ``url`` retrying transient failures, returning the body text."""
    policy = policy or RetryPolicy()
    last_error: Exception | None = None
    for attempt in range(policy.attempts):
        try:
            response = await client.get(url, timeout=30.0)
        except httpx.TransportError as exc:
            last_error = exc
        else:
            if response.status_code not in policy.retry_status:
                response.raise_for_status()
                return response.text
            last_error = RuntimeError(f"status {response.status_code} for {url}")
        delay = policy.delay_for(attempt)
        LOGGER.warning("retrying %s in %.2fs (attempt %d)", url, delay, attempt + 1)
        await asyncio.sleep(delay)
    raise RuntimeError(f"exhausted retries for {url}") from last_error
