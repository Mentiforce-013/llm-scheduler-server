"""Route a single batched generate() call to per-request text streams."""
import time

from transformers import TextStreamer
from transformers.generation.streamers import BaseStreamer

from batching_scheduler.utils import metrics


class RequestTextStreamer(TextStreamer):
    def __init__(self, tokenizer, request):
        super().__init__(tokenizer, skip_prompt=False, skip_special_tokens=True)
        self.request = request
        self.chunks = []

    def on_finalized_text(self, text, stream_end=False):
        if not text or self.request.cancelled:
            return
        self.chunks.append(text)
        if self.request.stream:
            self.request.emit_delta(text)


class BatchTextStreamer(BaseStreamer):
    """One token row per request; ignore padding after that row's first EOS."""

    def __init__(self, tokenizer, requests, eos_token_id):
        self.requests = requests
        self.rows = [RequestTextStreamer(tokenizer, req) for req in requests]
        if eos_token_id is None:
            self.eos_ids = set()
        elif isinstance(eos_token_id, int):
            self.eos_ids = {eos_token_id}
        else:
            self.eos_ids = set(eos_token_id)
        self.finished = [False] * len(requests)
        self.saw_prompt = False
        self.ended = False

    def put(self, value):
        # HF first supplies the complete padded prompt tensor, then [batch] tokens.
        if not self.saw_prompt:
            if value.ndim != 2 or value.shape[0] != len(self.requests):
                raise ValueError("Streamer prompt rows must match the request batch")
            self.saw_prompt = True
            return

        value = value.detach().cpu().reshape(-1)
        if value.numel() != len(self.requests):
            raise ValueError("Streamer token rows must match the request batch")
        for i, token_id in enumerate(value.tolist()):
            request = self.requests[i]
            if self.finished[i] or request.cancelled:
                continue
            now = time.monotonic()
            if request.first_token_time is None:
                request.first_token_time = now
                metrics.TTFT.observe(now - request.arrival_time_monotonic)
            request.output_tokens += 1
            request.completion_time = now
            self.rows[i].put(value[i:i + 1])
            if token_id in self.eos_ids:
                self.finished[i] = True
                self.rows[i].end()

    def end(self):
        if self.ended:
            return
        self.ended = True
        for i, row in enumerate(self.rows):
            if not self.finished[i]:
                row.end()
