import asyncio
import logging
import time
from typing import Any, Dict, Optional

from batching_scheduler.engine.batch_processor import BatchProcessor
from batching_scheduler.engine.model_manager import ModelManager
from batching_scheduler.schedulers.factory import SchedulerFactory
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig
from batching_scheduler.utils import metrics
from batching_scheduler.utils.gpu_monitor_async import AsyncGPUMonitor
from batching_scheduler.utils.metrics_history import (
    MetricsHistoryBuffer,
    collect_metrics_history
)

logger = logging.getLogger(__name__)


class BatchingServer:
    """
    The main server class that orchestrates the batching and processing loop.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model_manager = ModelManager(config)
        self.scheduler = SchedulerFactory.create_scheduler(config.scheduler, config)
        self.batch_processor: BatchProcessor | None = None

        # Background GPU monitoring (runs in separate thread)
        self.gpu_monitor = AsyncGPUMonitor(
            device=config.device,
            interval=config.gpu_monitoring_interval
        )

        # Metrics history buffer (optional, enabled by default)
        self.metrics_history = MetricsHistoryBuffer(
            maxlen=config.metrics_history_size
        ) if config.metrics_history_enabled else None

        self._running = False
        self._last_throughput_update = time.time()
        self._tokens_since_last_update = {"input": 0, "output": 0}
        self._history_task: Optional[asyncio.Task] = None

        # Event for batch completion signaling (created in startup to match event loop)
        self.batch_completed: Optional[asyncio.Event] = None
        self.request_arrived: Optional[asyncio.Event] = None

    async def startup(self):
        """Initializes the server and starts the processing loop."""
        logger.info("Starting up BatchingServer...")
        self.model_manager.load_model()
        self.batch_processor = BatchProcessor(self.model_manager)
        self._running = True

        # Create event in the current event loop (avoids loop binding issues)
        self.batch_completed = asyncio.Event()
        self.request_arrived = asyncio.Event()

        # Start background GPU monitoring (non-blocking, separate thread)
        self.gpu_monitor.start()

        # Start event-driven metrics history collection (asyncio task)
        if self.metrics_history:
            self._history_task = asyncio.create_task(
                collect_metrics_history(
                    self,
                    self.metrics_history,
                    self.config.metrics_history_interval
                )
            )
            logger.info("Metrics history collection started")

        # Start processing loop
        asyncio.create_task(self._processing_loop())

        logger.info("BatchingServer startup complete.")

    async def shutdown(self):
        """Stops the processing loop and cleans up resources."""
        logger.info("Shutting down BatchingServer...")
        self._running = False
        if self.request_arrived:
            self.request_arrived.set()

        # Stop background GPU monitoring
        self.gpu_monitor.stop()

        # Cancel metrics history collection task
        if self._history_task:
            self._history_task.cancel()
            try:
                await self._history_task
            except asyncio.CancelledError:
                pass  # Expected

        # Process any remaining requests in the queue
        remaining_count = 0
        if self.scheduler.has_pending_requests():
            # Notify all remaining requests that server is shutting down
            shutdown_error = RuntimeError("Server is shutting down")
            while self.scheduler.has_pending_requests():
                batch, batch_size = self.scheduler.get_batch() if hasattr(self.scheduler, 'get_batch') else ([], 0)
                if batch_size == 0:
                    # Fallback: directly access queue if get_batch doesn't return anything
                    if hasattr(self.scheduler, 'queue') and self.scheduler.queue:
                        request = self.scheduler.queue.popleft()
                        request.set_error(shutdown_error)
                        remaining_count += 1
                    else:
                        break
                else:
                    for request in batch:
                        request.set_error(shutdown_error)
                        remaining_count += 1

            logger.warning(f"Cancelled {remaining_count} pending requests due to shutdown")

        logger.info("BatchingServer shutdown complete.")

    async def add_request(self, request_data: Dict[str, Any]) -> Request:
        """Creates a Request object and adds it to the scheduler."""
        request = Request(request_data)
        self.scheduler.add_request(request)
        if self.request_arrived:
            self.request_arrived.set()
        return request

    async def _processing_loop(self):
        """The core loop that continuously checks for batches and processes them."""
        logger.info("Starting processing loop.")
        next_intended_deadline = time.monotonic()
        next_wake_reason = "post_batch"
        while self._running:
            actual_wakeup = time.monotonic()
            drift_ms = (actual_wakeup - next_intended_deadline) * 1000.0
            logger.debug(
                "scheduler_wakeup intended_deadline=%.6f actual_wakeup=%.6f drift_ms=%.3f wake_reason=%s",
                next_intended_deadline,
                actual_wakeup,
                drift_ms,
                next_wake_reason,
            )

            # Update queue length metric
            metrics.SCHEDULER_QUEUE_LENGTH.set(len(self.scheduler.queue))

            batch, batch_size = self.scheduler.get_batch()
            processed_batch = False
            if batch_size > 0:
                processed_batch = True
                logger.info(f"Processing batch of size: {batch_size}")
                metrics.BATCH_SIZE.observe(batch_size)
                start_time = time.time()

                if self.batch_processor:
                    try:
                        results = await asyncio.to_thread(self.batch_processor.process_batch, batch)
                        # Set the result for each request in the batch
                        for request, result in zip(batch, results):
                            if request.error is not None:
                                request.set_error(request.error)
                                continue
                            request.set_result(result)

                            # Accumulate tokens for throughput calculation
                            self._tokens_since_last_update["input"] += request.input_tokens
                            self._tokens_since_last_update["output"] += request.output_tokens
                    except Exception as e:
                        logger.error(f"Error processing batch: {e}", exc_info=True)
                        # Set the error for all requests in the batch
                        for request in batch:
                            request.set_error(e)
                    finally:
                        latency = time.time() - start_time
                        metrics.BATCH_PROCESSING_LATENCY.observe(latency)
                else:
                    logger.error("BatchProcessor not initialized.")

                # Signal batch completion for event-driven metrics collection
                self.batch_completed.set()
                self.batch_completed.clear()

            # Update token throughput metrics periodically
            self._update_throughput_metrics()

            # Scheduler controls when next release decision should be checked.
            wait_s = self.scheduler.next_check_delay_s()
            # Keep periodic throughput updates alive even when idle.
            wait_s = 1.0 if wait_s is None else min(wait_s, 1.0)

            if wait_s <= 0.0:
                next_intended_deadline = time.monotonic()
                next_wake_reason = "post_batch" if processed_batch else "timeout"
                await asyncio.sleep(0)
                continue

            wait_start = time.monotonic()
            next_intended_deadline = wait_start + wait_s
            if self.request_arrived:
                try:
                    await asyncio.wait_for(self.request_arrived.wait(), timeout=wait_s)
                    next_wake_reason = "arrival"
                except asyncio.TimeoutError:
                    next_wake_reason = "timeout"
                finally:
                    self.request_arrived.clear()
            else:
                await asyncio.sleep(wait_s)
                next_wake_reason = "timeout"
        logger.info("Processing loop stopped.")

    def _update_throughput_metrics(self):
        """Updates token throughput metrics."""
        current_time = time.time()
        elapsed = current_time - self._last_throughput_update

        # Update throughput every second
        if elapsed >= 1.0:
            for token_type in ["input", "output"]:
                tokens = self._tokens_since_last_update[token_type]
                throughput = tokens / elapsed if elapsed > 0 else 0
                metrics.TOKEN_THROUGHPUT.labels(type=token_type).set(throughput)
                self._tokens_since_last_update[token_type] = 0

            self._last_throughput_update = current_time

