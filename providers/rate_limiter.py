"""
providers/rate_limiter.py — Thread-safe sliding window rate limiter.

Each provider gets its own RateLimiter instance (held by the provider object).
The limiter ensures we never exceed the provider's free-tier RPM.

Usage
─────
    limiter = RateLimiter(requests_per_minute=15)
    limiter.acquire()   # blocks until a slot is available
    response = api.call(...)

Free-tier limits (as of mid-2025)
──────────────────────────────────
  Groq   (most models)    : 30 RPM
  Gemini 1.5 Flash        : 15 RPM
  Gemini 2.0 Flash Lite   : 30 RPM
  Ollama (local)          : unlimited
"""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """
    Sliding window rate limiter.

    Tracks the timestamps of the last N requests in a deque. Before
    each request, if the window is full, sleeps until the oldest request
    falls outside the 60-second window.

    Thread-safe via a Lock. Suitable for use with ThreadPoolExecutor.

    Parameters
    ----------
    requests_per_minute : int
        Maximum requests allowed per 60-second window.
    buffer_factor : float
        Multiply the sleep duration by this factor to avoid edge races.
        Default 1.1 = 10% buffer. Helps stay reliably under free-tier limits.

    Example
    -------
        limiter = RateLimiter(requests_per_minute=15)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(call_with_limit, limiter) for _ in range(50)]
    """

    def __init__(
        self,
        requests_per_minute: int = 30,
        buffer_factor: float = 1.1,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self.rpm = requests_per_minute
        self.buffer_factor = buffer_factor
        self._window_seconds = 60.0
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """
        Block until a request slot is available, then claim it.

        This is the only method callers need to use.
        Call it immediately before making an API request.
        """
        with self._lock:
            now = time.monotonic()
            cutoff = now - self._window_seconds

            # Drop timestamps outside the sliding window
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.rpm:
                # Must wait until the oldest timestamp falls out of the window
                oldest = self._timestamps[0]
                wait_until = oldest + self._window_seconds
                sleep_duration = (wait_until - now) * self.buffer_factor
                if sleep_duration > 0:
                    # Release lock during sleep so other threads can update state
                    self._lock.release()
                    try:
                        time.sleep(sleep_duration)
                    finally:
                        self._lock.acquire()
                    # Recompute after sleep
                    now = time.monotonic()
                    cutoff = now - self._window_seconds
                    while self._timestamps and self._timestamps[0] <= cutoff:
                        self._timestamps.popleft()

            self._timestamps.append(time.monotonic())

    @property
    def current_count(self) -> int:
        """Number of requests in the current 60-second window (snapshot)."""
        with self._lock:
            now = time.monotonic()
            cutoff = now - self._window_seconds
            return sum(1 for t in self._timestamps if t > cutoff)

    def __repr__(self) -> str:
        return f"RateLimiter(rpm={self.rpm}, current={self.current_count})"


# ---------------------------------------------------------------------------
# Sentinel: unlimited (for local backends like Ollama)
# ---------------------------------------------------------------------------

class UnlimitedRateLimiter(RateLimiter):
    """
    No-op rate limiter for local providers (Ollama).
    acquire() returns immediately without sleeping.
    """
    def __init__(self) -> None:
        super().__init__(requests_per_minute=1_000_000)

    def acquire(self) -> None:
        pass  # No limiting needed for local inference
