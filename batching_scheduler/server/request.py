import asyncio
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
    finish_reason: Optional[str] = None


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
        self.released_at: Optional[float] = None
        self.stream_queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            # Direct CPU checks run synchronously without an HTTP event loop.
            self._loop = None
        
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

    def _emit(self, event: StreamEvent):
        # Model generation runs in a worker. Wake the event loop directly so
        # waiting clients never compete with inference for executor threads.
        if self._loop is None:
            self.stream_queue.put_nowait(event)
        else:
            self._loop.call_soon_threadsafe(self.stream_queue.put_nowait, event)

    def emit_delta(self, text: str):
        self._emit(StreamEvent(kind="delta", text=text, created=int(time.time())))

    def emit_final(self, usage: Dict[str, int], finish_reason: str = "stop"):
        self._emit(StreamEvent(kind="final", usage=usage, finish_reason=finish_reason,
                               created=int(time.time())))

    def emit_error(self, error_message: str):
        self._emit(StreamEvent(kind="error", error=error_message, created=int(time.time())))

    def emit_done(self):
        self._emit(StreamEvent(kind="done", created=int(time.time())))
