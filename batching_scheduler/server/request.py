import asyncio
import time
import uuid
from typing import Any, Dict, Optional


class Request:
    """
    Represents a single inference request with its associated data and completion event.
    """

    def __init__(self, request_data: Dict[str, Any]):
        self.request_id: str = f"req_{uuid.uuid4()}"
        self.arrival_time: float = time.time()
        self.arrival_time_monotonic: float = time.monotonic()
        self.request_data: Dict[str, Any] = request_data
        self.completion_event: asyncio.Event = asyncio.Event()
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[Exception] = None
        
        # Token-level metrics
        self.first_token_time: Optional[float] = None
        self.completion_time: Optional[float] = None
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def set_result(self, result: Dict[str, Any]):
        """Sets the successful result and notifies the waiting handler."""
        self.result = result
        self.completion_event.set()

    def set_error(self, error: Exception):
        """Sets an error and notifies the waiting handler."""
        self.error = error
        self.completion_event.set()

    async def wait_for_completion(self):
        """Waits until the request has been processed and a result is set."""
        await self.completion_event.wait()
