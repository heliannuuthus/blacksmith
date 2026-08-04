"""In-memory aggregate traffic counters for the control-plane proxy."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Dict, Optional


class TrafficMetrics:
    """Track aggregate request and byte counts without retaining request content."""

    def __init__(self) -> None:
        """Initialize empty counters and a monotonic uptime reference."""

        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._total_requests = 0
        self._active_requests = 0
        self._request_bytes = 0
        self._response_bytes = 0
        self._error_responses = 0
        self._last_request_at: Optional[str] = None

    def start_request(self, request_bytes: int) -> None:
        """Record a new proxied request.

        Args:
            request_bytes: Size of the buffered request body in bytes.
        """

        with self._lock:
            self._total_requests += 1
            self._active_requests += 1
            self._request_bytes += max(request_bytes, 0)
            self._last_request_at = datetime.now(timezone.utc).isoformat()

    def add_response_bytes(self, response_bytes: int) -> None:
        """Add bytes emitted by an upstream streaming response.

        Args:
            response_bytes: Size of the latest response chunk in bytes.
        """

        with self._lock:
            self._response_bytes += max(response_bytes, 0)

    def finish_request(self, status_code: int = 200, failed: bool = False) -> None:
        """Mark an active request as complete.

        Args:
            status_code: Final upstream HTTP status code when one is available.
            failed: Whether transport or streaming failed independently of status.
        """

        with self._lock:
            self._active_requests = max(self._active_requests - 1, 0)
            if failed or status_code >= 400:
                self._error_responses += 1

    def snapshot(self) -> Dict[str, object]:
        """Return a stable, secret-free metrics snapshot."""

        with self._lock:
            return {
                "total_requests": self._total_requests,
                "active_requests": self._active_requests,
                "request_bytes": self._request_bytes,
                "response_bytes": self._response_bytes,
                "error_responses": self._error_responses,
                "uptime_seconds": int(time.monotonic() - self._started_at),
                "last_request_at": self._last_request_at,
            }


traffic_metrics = TrafficMetrics()
