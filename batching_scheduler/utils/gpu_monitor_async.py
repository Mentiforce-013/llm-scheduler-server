"""
Asynchronous GPU monitoring using background thread.

Prevents blocking the main event loop while still collecting
PyTorch memory statistics for correlation with app metrics.

For comprehensive GPU metrics (utilization, power, temperature),
use NVIDIA DCGM Exporter as a sidecar container instead.
"""

import logging
import threading
import time
from typing import Optional

import torch

from batching_scheduler.utils import metrics

# Try to import pynvml for GPU utilization monitoring
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

logger = logging.getLogger(__name__)


class AsyncGPUMonitor:
    """
    Background thread-based GPU memory monitor.

    Collects PyTorch CUDA memory stats without blocking the event loop.
    This provides lightweight memory monitoring suitable for correlation
    with application-level metrics.

    Architecture:
        - Runs in a separate daemon thread
        - Polls GPU memory at configurable intervals (default: 1s)
        - Updates Prometheus metrics (thread-safe operations)
        - Gracefully handles startup/shutdown
        - Falls back silently on CPU-only systems

    For production deployments requiring comprehensive GPU telemetry
    (utilization, power, temperature, etc.), use NVIDIA DCGM Exporter
    as a sidecar container instead.

    Example:
        >>> monitor = AsyncGPUMonitor(device="cuda", interval=1.0)
        >>> monitor.start()
        >>> # ... server runs ...
        >>> monitor.stop()
    """

    def __init__(self, device: str = "cuda", interval: float = 1.0):
        """
        Initialize GPU monitor.

        Args:
            device: CUDA device string (e.g., "cuda" or "cuda:0")
            interval: Polling interval in seconds (default: 1.0)
                     Lower values increase overhead but improve granularity.
                     Recommended: 1.0-5.0 seconds for production.
        """
        self.device = device
        self.interval = interval
        self.cuda_available = torch.cuda.is_available() and device.startswith("cuda")
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._device_id = 0
        self._nvml_handle = None
        self._nvml_initialized = False

        # Parse device ID if specified (e.g., "cuda:1" -> device_id=1)
        if ":" in device:
            try:
                self._device_id = int(device.split(":")[1])
            except (ValueError, IndexError):
                logger.warning(f"Invalid device format: {device}, using device 0")
                self._device_id = 0

        if not self.cuda_available and device.startswith("cuda"):
            logger.warning(
                f"CUDA device requested ({device}) but CUDA not available. "
                "GPU monitoring will be disabled."
            )

        # Initialize pynvml for GPU utilization monitoring (if available)
        if self.cuda_available and PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_id)
                self._nvml_initialized = True
                logger.info(f"pynvml initialized for GPU utilization monitoring (device {self._device_id})")
            except Exception as e:
                logger.warning(f"Failed to initialize pynvml: {e}. GPU utilization will not be monitored.")
                self._nvml_initialized = False

    def start(self):
        """
        Start background monitoring thread.

        This is a non-blocking call that starts a daemon thread.
        The thread will automatically exit when the main process exits.

        Thread-safety: Safe to call multiple times (idempotent).
        """
        metrics.GPU_MEMORY_AVAILABLE.set(0)
        metrics.GPU_UTILIZATION_AVAILABLE.set(0)
        if not self.cuda_available:
            logger.info("GPU monitoring disabled (CPU mode or CUDA unavailable)")
            return

        if self._running:
            logger.warning("GPU monitor already running")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._monitoring_loop,
            daemon=True,  # Thread exits when main process exits
            name="AsyncGPUMonitor"
        )
        self._thread.start()
        logger.info(
            f"GPU monitoring started (device={self.device}, "
            f"interval={self.interval}s, thread={self._thread.name})"
        )

    def stop(self):
        """
        Stop background monitoring thread.

        Waits up to 5 seconds for graceful shutdown.
        If the thread doesn't stop, logs a warning but continues.

        Thread-safety: Safe to call multiple times (idempotent).
        """
        if not self._running:
            return

        logger.info("Stopping GPU monitoring...")
        self._running = False

        if self._thread:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning(
                    "GPU monitor thread did not stop cleanly within 5 seconds. "
                    "Thread will be abandoned (daemon will exit with process)."
                )
            else:
                logger.info("GPU monitoring stopped cleanly")

        self._thread = None

        # Shutdown pynvml if it was initialized
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
                self._nvml_initialized = False
                logger.info("pynvml shutdown complete")
            except Exception as e:
                logger.warning(f"Error shutting down pynvml: {e}")

    def _monitoring_loop(self):
        """
        Background monitoring loop (runs in separate thread).

        This method should never be called directly - it's invoked
        by the background thread started in start().

        The loop:
        1. Collects PyTorch CUDA memory stats
        2. Updates Prometheus metrics (thread-safe)
        3. Sleeps for the configured interval
        4. Repeats until stop() is called

        Error handling: Logs errors but continues running to prevent
        transient GPU issues from killing the monitoring thread.
        """
        logger.debug(f"GPU monitoring loop started in thread {threading.current_thread().name}")

        while self._running:
            try:
                # Collect PyTorch memory stats
                # These are blocking calls, but we're in a background thread
                # so they don't block the main event loop
                allocated = torch.cuda.memory_allocated(self._device_id)
                reserved = torch.cuda.memory_reserved(self._device_id)
                peak = torch.cuda.max_memory_allocated(self._device_id)

                # Update Prometheus metrics (bytes)
                # The Prometheus client library is thread-safe, so these
                # calls are safe from the background thread
                metrics.GPU_MEMORY_ALLOCATED.set(allocated)
                metrics.GPU_MEMORY_RESERVED.set(reserved)
                metrics.GPU_MEMORY_PEAK.set(peak)

                # Update metrics in MB (for client compatibility)
                allocated_mb = allocated / (1024 ** 2)
                reserved_mb = reserved / (1024 ** 2)
                metrics.GPU_MEMORY_ALLOCATED_MB.set(allocated_mb)
                metrics.GPU_MEMORY_RESERVED_MB.set(reserved_mb)
                metrics.GPU_MEMORY_AVAILABLE.set(1)

                # Collect GPU utilization if pynvml is available
                utilization_percent = None
                if self._nvml_initialized and self._nvml_handle:
                    try:
                        util_rates = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                        utilization_percent = util_rates.gpu
                        metrics.GPU_UTILIZATION_PERCENT.set(utilization_percent)
                        metrics.GPU_UTILIZATION_AVAILABLE.set(1)
                    except Exception as e:
                        metrics.GPU_UTILIZATION_AVAILABLE.set(0)
                        logger.warning(f"Failed to get GPU utilization: {e}")

                logger.debug(
                    f"GPU stats updated: allocated={allocated_mb:.1f}MB, "
                    f"reserved={reserved_mb:.1f}MB, peak={peak/1e6:.1f}MB"
                    + (f", utilization={utilization_percent}%" if utilization_percent is not None else "")
                )

            except RuntimeError as e:
                metrics.GPU_MEMORY_AVAILABLE.set(0)
                metrics.GPU_UTILIZATION_AVAILABLE.set(0)
                # CUDA errors (device not available, OOM, etc.)
                logger.error(f"CUDA error in GPU monitoring loop: {e}")
                # Continue running - might be transient

            except Exception as e:
                metrics.GPU_MEMORY_AVAILABLE.set(0)
                metrics.GPU_UTILIZATION_AVAILABLE.set(0)
                # Unexpected errors
                logger.error(f"Unexpected error in GPU monitoring loop: {e}", exc_info=True)
                # Continue running - don't let one error kill monitoring

            # Sleep in background thread (does not block event loop)
            # Use time.sleep(), not asyncio.sleep() - we're in a thread, not coroutine
            time.sleep(self.interval)

        logger.debug("GPU monitoring loop exited")

    def is_running(self) -> bool:
        """
        Check if the monitoring thread is currently running.

        Returns:
            True if monitoring is active, False otherwise.
        """
        return self._running and self._thread is not None and self._thread.is_alive()

    def get_stats_sync(self) -> Optional[dict]:
        """
        Get current GPU memory stats synchronously (blocking call).

        This is provided for testing and debugging purposes.
        Production code should read metrics from Prometheus instead.

        Returns:
            Dictionary with 'allocated', 'reserved', 'peak' in bytes,
            or None if CUDA is not available.
        """
        if not self.cuda_available:
            return None

        try:
            return {
                "allocated": torch.cuda.memory_allocated(self._device_id),
                "reserved": torch.cuda.memory_reserved(self._device_id),
                "peak": torch.cuda.max_memory_allocated(self._device_id),
            }
        except Exception as e:
            logger.error(f"Error getting GPU stats: {e}")
            return None

