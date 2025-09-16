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
        self._running = False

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
            
            # Sleep for a short duration to prevent busy-waiting
            await asyncio.sleep(0.01)
        logger.info("Processing loop stopped.")

