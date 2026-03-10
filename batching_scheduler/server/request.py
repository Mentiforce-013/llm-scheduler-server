import asyncio
import queue
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class StreamEvent:
    """Represents a streaming event for SSE responses."""

    kind: str
    text: str = ""
    usage: Optional[Dict[str, int]] = None
    error: Optional[str] = None
    created: Optional[int] = None


class Request:
    """
    Represents a single inference request with its associated data and completion event.
    """

    def __init__(self, request_data: Dict[str, Any]):
        self.request_id: str = f"req_{uuid.uuid4()}"
        self.arrival_time: float = time.time()
        self.arrival_time_monotonic: float = time.monotonic()
        self.request_data: Dict[str, Any] = request_data
        self.stream: bool = bool(request_data.get("stream", False))
        self.cancelled: bool = False
        self.completion_event: asyncio.Event = asyncio.Event()
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[Exception] = None
        self.stream_queue: queue.Queue[StreamEvent] = queue.Queue()
        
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

    def emit_delta(self, text: str):
        """Pushes a token/text delta into the stream queue."""
        self.stream_queue.put(StreamEvent(kind="delta", text=text, created=int(time.time())))

    def emit_final(self, usage: Dict[str, int]):
        """Pushes a terminal chunk (with usage) into the stream queue."""
        self.stream_queue.put(StreamEvent(kind="final", usage=usage, created=int(time.time())))

    def emit_error(self, error_message: str):
        """Pushes an error event into the stream queue."""
        self.stream_queue.put(StreamEvent(kind="error", error=error_message, created=int(time.time())))

    def emit_done(self):
        """Signals stream termination."""
        self.stream_queue.put(StreamEvent(kind="done", created=int(time.time())))
