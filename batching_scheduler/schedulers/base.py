from abc import ABC, abstractmethod
from typing import List, Tuple

from batching_scheduler.server.request import Request


class BaseScheduler(ABC):
    """
    Abstract Base Class for all scheduling algorithms.

    Defines the core interface for adding requests and retrieving batches
    of requests for processing.
    """

    @abstractmethod
    def add_request(self, request: Request):
        """
        Adds a new request to the scheduler's queue.

        Args:
            request: The request object to be scheduled.
        """
        raise NotImplementedError

    @abstractmethod
    def get_batch(self) -> Tuple[List[Request], int]:
        """
        Retrieves a batch of requests that are ready for processing.

        This method should implement the core scheduling logic, such as
        checking for batch size and timeouts.

        Returns:
            A tuple containing a list of request objects and the size of the batch.
            Returns an empty list if no batch is ready.
        """
        raise NotImplementedError

    @abstractmethod
    def has_pending_requests(self) -> bool:
        """
        Checks if there are any requests waiting to be processed.

        Returns:
            True if there are pending requests, False otherwise.
        """
        raise NotImplementedError
