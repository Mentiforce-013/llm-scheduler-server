import asyncio
import logging
import time
from typing import Any, Dict

from batching_scheduler.engine.batch_processor import BatchProcessor
from batching_scheduler.engine.model_manager import ModelManager
from batching_scheduler.schedulers.factory import SchedulerFactory
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig
from batching_scheduler.utils import metrics
from batching_scheduler.utils.gpu_monitor import GPUMonitor

logger = logging.getLogger(__name__)


class BatchingServer:
    """
    The main server class that orchestrates the batching and processing loop.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model_manager = ModelManager(config)
        self.scheduler = SchedulerFactory.create_scheduler(config.scheduler)
        self.batch_processor: BatchProcessor | None = None
        self.gpu_monitor = GPUMonitor(config.device)
        self._running = False
        self._last_throughput_update = time.time()
        self._tokens_since_last_update = {"input": 0, "output": 0}

    async def startup(self):
        """Initializes the server and starts the processing loop."""
        logger.info("Starting up BatchingServer...")
        self.model_manager.load_model()
        self.batch_processor = BatchProcessor(self.model_manager)
        self._running = True
        asyncio.create_task(self._processing_loop())
        logger.info("BatchingServer startup complete.")

    async def shutdown(self):
        """Stops the processing loop and cleans up resources."""
        logger.info("Shutting down BatchingServer...")
        self._running = False
        # TODO: Add logic to process any remaining requests in the queue
        logger.info("BatchingServer shutdown complete.")

    async def add_request(self, request_data: Dict[str, Any]) -> Request:
        """Creates a Request object and adds it to the scheduler."""
        request = Request(request_data)
        self.scheduler.add_request(request)
        return request

    async def _processing_loop(self):
        """The core loop that continuously checks for batches and processes them."""
        logger.info("Starting processing loop.")
        while self._running:
            # Update queue length metric
            metrics.SCHEDULER_QUEUE_LENGTH.set(len(self.scheduler.queue))

            # Update GPU memory metrics periodically
            self._update_gpu_metrics()

            batch, batch_size = self.scheduler.get_batch()
            if batch_size > 0:
                logger.info(f"Processing batch of size: {batch_size}")
                metrics.BATCH_SIZE.observe(batch_size)
                start_time = time.time()
                
                if self.batch_processor:
                    try:
                        results = self.batch_processor.process_batch(batch)
                        # Set the result for each request in the batch
                        for request, result in zip(batch, results):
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
                        
                        # Update GPU memory after batch processing
                        self._update_gpu_metrics()
                else:
                    logger.error("BatchProcessor not initialized.")
            
            # Update token throughput metrics periodically
            self._update_throughput_metrics()
            
            # Sleep for a short duration to prevent busy-waiting
            await asyncio.sleep(0.01)
        logger.info("Processing loop stopped.")
    
    def _update_gpu_metrics(self):
        """Updates GPU memory metrics."""
        gpu_stats = self.gpu_monitor.get_memory_stats()
        if gpu_stats:
            metrics.GPU_MEMORY_ALLOCATED.set(gpu_stats["allocated"])
            metrics.GPU_MEMORY_RESERVED.set(gpu_stats["reserved"])
            metrics.GPU_MEMORY_PEAK.set(gpu_stats["peak"])
    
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

