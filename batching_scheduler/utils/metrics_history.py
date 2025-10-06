"""
Metrics history collection for time-series analysis.

Provides a thread-safe circular buffer for storing historical metrics
data points and an event-driven collection mechanism that responds to
batch completions while also capturing idle periods.
"""

import asyncio
import logging
import time
from collections import deque
from threading import Lock
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class MetricsHistoryBuffer:
    """
    Thread-safe circular buffer for storing time-series metrics.

    Uses a collections.deque with maxlen for automatic eviction of oldest
    data when the buffer is full. Thread-safe via Lock for concurrent
    access from asyncio tasks and HTTP request handlers.

    Architecture:
        - Fixed-size circular buffer (no unbounded growth)
        - Automatic timestamping on insertion
        - Time-window filtering for queries
        - Thread-safe for concurrent readers/writers
        - Memory-bounded (typical: ~500KB for 1000 points)

    Example:
        >>> buffer = MetricsHistoryBuffer(maxlen=1000)
        >>> buffer.add_data_point({"throughput": 150, "latency_p95": 0.45})
        >>> history = buffer.get_history(window_seconds=60)  # Last minute
        >>> print(f"Collected {len(history)} points")
    """

    def __init__(self, maxlen: int = 1000):
        """
        Initialize history buffer.

        Args:
            maxlen: Maximum number of data points to store.
                   Older points are automatically evicted when full.
                   Default: 1000 points (~500KB memory)
                   Recommended: 1000-10000 for production
        """
        self._buffer = deque(maxlen=maxlen)
        self._lock = Lock()
        self._maxlen = maxlen

        logger.info(f"Metrics history buffer initialized (maxlen={maxlen})")

    def add_data_point(self, data: Dict[str, Any]):
        """
        Add a timestamped data point to the buffer.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Args:
            data: Dictionary containing metrics data. Will be augmented
                 with a 'timestamp' field (Unix epoch float).

        Example:
            >>> buffer.add_data_point({
            ...     "throughput": {"tokens_per_second": 150},
            ...     "latency": {"p95": 0.45, "p99": 0.82}
            ... })
        """
        with self._lock:
            point = {
                "timestamp": time.time(),
                **data
            }
            self._buffer.append(point)

            logger.debug(
                f"Added data point (buffer size: {len(self._buffer)}/{self._maxlen})"
            )

    def get_history(self, window_seconds: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get historical data points, optionally filtered by time window.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Args:
            window_seconds: Optional time window in seconds. If provided,
                           only returns points within the last N seconds.
                           If None, returns all available points.

        Returns:
            List of data point dictionaries, ordered oldest to newest.
            Each point includes a 'timestamp' field.

        Example:
            >>> # Get last 5 minutes
            >>> recent = buffer.get_history(window_seconds=300)
            >>>
            >>> # Get all history
            >>> all_history = buffer.get_history()
        """
        with self._lock:
            if window_seconds is None:
                # Return all points
                result = list(self._buffer)
                logger.debug(f"Retrieved all {len(result)} data points")
                return result

            # Filter by time window
            cutoff = time.time() - window_seconds
            result = [p for p in self._buffer if p["timestamp"] >= cutoff]

            logger.debug(
                f"Retrieved {len(result)} data points "
                f"(window={window_seconds}s, total_buffer={len(self._buffer)})"
            )
            return result

    def clear(self):
        """
        Clear all historical data from the buffer.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Use cases:
            - Testing/debugging
            - Manual reset after configuration changes
            - Memory pressure mitigation
        """
        with self._lock:
            old_size = len(self._buffer)
            self._buffer.clear()
            logger.info(f"Cleared metrics history buffer ({old_size} points removed)")

    def size(self) -> int:
        """
        Get the current number of data points in the buffer.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Returns:
            Integer count of stored data points.
        """
        with self._lock:
            return len(self._buffer)

    def get_oldest_timestamp(self) -> Optional[float]:
        """
        Get the timestamp of the oldest data point in the buffer.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Returns:
            Unix epoch timestamp (float) of oldest point, or None if buffer is empty.
        """
        with self._lock:
            if len(self._buffer) == 0:
                return None
            return self._buffer[0]["timestamp"]

    def get_newest_timestamp(self) -> Optional[float]:
        """
        Get the timestamp of the newest data point in the buffer.

        Thread-safety: Safe to call from multiple threads/tasks concurrently.

        Returns:
            Unix epoch timestamp (float) of newest point, or None if buffer is empty.
        """
        with self._lock:
            if len(self._buffer) == 0:
                return None
            return self._buffer[-1]["timestamp"]


async def collect_metrics_history(
    server: Any,  # BatchingServer (avoiding circular import)
    buffer: MetricsHistoryBuffer,
    interval: float
):
    """
    Event-driven metrics history collection with timeout fallback.

    This function implements a hybrid collection strategy:
    1. Waits for batch completion events (low-latency, responsive)
    2. Falls back to timeout if no batches (captures idle state)

    This ensures we collect metrics immediately after processing (when
    throughput/latency are most relevant) while also recording periods
    of zero throughput (idle server state).

    Architecture benefits:
        - Low latency: Collects within ~1ms of batch completion
        - Complete coverage: Timeout ensures idle periods are captured
        - Non-blocking: Runs in separate asyncio task
        - Resource efficient: Only wakes on events or timeout

    Args:
        server: BatchingServer instance (provides batch_completed event
               and _running flag)
        buffer: MetricsHistoryBuffer to store collected data
        interval: Maximum time between collections in seconds (timeout).
                 Recommended: 5-30 seconds for production.

    Example:
        >>> buffer = MetricsHistoryBuffer(maxlen=1000)
        >>> task = asyncio.create_task(
        ...     collect_metrics_history(server, buffer, interval=5.0)
        ... )
        >>> # ... server runs ...
        >>> task.cancel()  # Stop collection
    """
    from batching_scheduler.utils.metrics_exporter import get_throughput_latency_data

    logger.info(
        f"Starting event-driven metrics history collection (interval={interval}s)"
    )

    collection_count = 0
    event_triggered_count = 0
    timeout_triggered_count = 0

    try:
        while server._running:
            triggered_by = "unknown"

            try:
                # Wait for batch completion with timeout
                # This is the KEY to hybrid event-driven + polling:
                # - If batch completes: immediate collection (event-driven)
                # - If timeout: collect anyway (polling fallback for idle)
                await asyncio.wait_for(
                    server.batch_completed.wait(),
                    timeout=interval
                )
                # Batch completed - immediate collection
                triggered_by = "batch_completion"
                event_triggered_count += 1
                logger.debug("Collecting metrics (triggered by batch completion)")

            except asyncio.TimeoutError:
                # Timeout - no batch in last N seconds
                # Still collect to capture idle state (zero throughput)
                triggered_by = "timeout"
                timeout_triggered_count += 1
                logger.debug(f"Collecting metrics (triggered by timeout after {interval}s)")

            # Collect current metrics snapshot
            # This function reads from Prometheus registry (fast, non-blocking)
            try:
                data = get_throughput_latency_data()
                data["collection_trigger"] = triggered_by  # Add metadata
                buffer.add_data_point(data)
                collection_count += 1

                # Log stats periodically
                if collection_count % 10 == 0:
                    logger.info(
                        f"Metrics history: {collection_count} collections "
                        f"({event_triggered_count} events, {timeout_triggered_count} timeouts), "
                        f"buffer size: {buffer.size()}"
                    )

            except Exception as e:
                logger.error(
                    f"Error collecting metrics history: {e}",
                    exc_info=True
                )
                # Continue collecting despite errors

    except asyncio.CancelledError:
        logger.info(
            f"Metrics history collection stopped "
            f"({collection_count} total collections, "
            f"{event_triggered_count} event-driven, "
            f"{timeout_triggered_count} timeout-driven)"
        )
        raise  # Re-raise to properly handle task cancellation

    except Exception as e:
        logger.error(
            f"Unexpected error in metrics history collection: {e}",
            exc_info=True
        )
        raise

