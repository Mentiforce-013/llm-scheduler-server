import time
from collections import deque
from typing import Deque, List, Optional, Tuple

from batching_scheduler.schedulers.base import BaseScheduler
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig


class NaiveScheduler(BaseScheduler):
    """
    A simple First-Come-First-Serve (FCFS) scheduler.

    This scheduler collects requests and forms a batch when either the
    maximum batch size is reached or the batch timeout is exceeded.
    """

    def __init__(self, config: ServerConfig):
        self.queue: Deque[Request] = deque()
        self.max_batch_size = config.max_batch_size
        self.batch_timeout = config.batch_timeout

    def add_request(self, request: Request):
        """Adds a request to the FCFS queue."""
        self.queue.append(request)

    def get_batch(self) -> Tuple[List[Request], int]:
        """
        Forms a batch based on FCFS, max batch size, and timeout.

        Returns:
            A tuple containing the list of requests and the batch size.
            Returns an empty list if no batch is ready.
        """
        if not self.queue:
            return [], 0

        # Check if the batch is ready based on size
        if len(self.queue) >= self.max_batch_size:
            return self._form_batch(self.max_batch_size)

        # Check if the batch is ready based on timeout
        first_request_time_monotonic = self.queue[0].arrival_time_monotonic
        if time.monotonic() - first_request_time_monotonic >= self.batch_timeout:
            return self._form_batch(len(self.queue))

        return [], 0

    def has_pending_requests(self) -> bool:
        """Checks if there are any requests in the queue."""
        return len(self.queue) > 0

    def next_check_delay_s(self) -> Optional[float]:
        """
        Returns the delay until naive policy can change batch readiness.
        """
        if not self.queue:
            return None

        if len(self.queue) >= self.max_batch_size:
            return 0.0

        first_request_time_monotonic = self.queue[0].arrival_time_monotonic
        remaining = self.batch_timeout - (time.monotonic() - first_request_time_monotonic)
        return max(0.0, remaining)

    def _form_batch(self, size: int) -> Tuple[List[Request], int]:
        """Extracts a batch of a given size from the front of the queue."""
        batch = [self.queue.popleft() for _ in range(size)]
        return batch, len(batch)
