import time
from itertools import groupby
import torch
from typing import List, Dict, Any
from transformers import PreTrainedModel, PreTrainedTokenizer

from batching_scheduler.engine.model_manager import ModelManager
from batching_scheduler.engine.batch_streamer import BatchTextStreamer
from batching_scheduler.server.request import Request
from batching_scheduler.utils import metrics


class BatchProcessor:
    """
    Handles the processing of a batch of requests.

    This class is responsible for tokenization, model inference, and
    detokenization for a given batch.
    """

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.model: PreTrainedModel = model_manager.get_model()
        self.tokenizer: PreTrainedTokenizer = model_manager.get_tokenizer()
        self.device = self.model.device
        self.model_name = self.model.name_or_path

        # Decoder-only generation requires left padding for unequal prompt lengths.
        self.tokenizer.padding_side = "left"

        # Ensure tokenizer has a padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def process_batch(self, batch: List[Request]) -> List[Dict[str, Any]]:
        """
        Generate one static batch for each consecutive group with equal
        output limits and special-token settings. JSON and SSE share the same per-row token accounting.

        Args:
            batch: A list of request objects. Each request is expected
                   to have a "prompt" key in its `request_data`.

        Returns:
            A list of response dictionaries, each containing the generated text.
        """
        results: List[Dict[str, Any]] = [{} for _ in batch]

        def fail(request, error):
            # Async completion events are signalled by the server's event loop.
            request.error = error
            if request.stream:
                request.emit_error(str(error))
                request.emit_done()

        active = []
        for index, request in enumerate(batch):
            if request.cancelled:
                fail(request, RuntimeError("Request cancelled by client"))
                continue
            try:
                limit = int(request.request_data.get("max_tokens", 50))
                if limit <= 0:
                    raise ValueError("max_tokens must be positive")
                active.append((index, request, limit))
            except (TypeError, ValueError) as error:
                fail(request, error)

        calls = 0
        def group_key(item):
            return item[2], item[1].request_data.get("add_special_tokens", True)

        for (limit, special), members in groupby(active, key=group_key):
            group = list(members)
            requests = [item[1] for item in group]
            try:
                prompts = [request.request_data.get("prompt", "") for request in requests]
                # Probe one token beyond the limit. Re-tokenize only a clipped
                # group to keep the tokenizer's padding and truncation rules.
                options = dict(add_special_tokens=special, return_tensors="pt", padding=True, truncation=True)
                encoded = self.tokenizer(prompts, max_length=513, **options)
                if encoded["input_ids"].shape[1] > 512:
                    clipped = (encoded["attention_mask"].sum(dim=1) > 512).sum().item()
                    metrics.PROMPT_TRUNCATIONS.inc(clipped)
                    encoded = self.tokenizer(prompts, max_length=512, **options)
                for request, mask in zip(requests, encoded["attention_mask"]):
                    request.input_tokens = int(mask.sum().item())
                    metrics.TOKENS_PROCESSED.labels(type="input").inc(request.input_tokens)
                encoded = {key: value.to(self.device) for key, value in encoded.items()}

                eos_token_id = self.model.generation_config.eos_token_id
                streamer = BatchTextStreamer(self.tokenizer, requests, eos_token_id)
                generation_start_time = time.time()
                with torch.inference_mode():
                    metrics.TENSOR_BATCH_SIZE.observe(encoded["input_ids"].shape[0])
                    calls += 1
                    self.model.generate(
                        **encoded,
                        max_new_tokens=limit,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=eos_token_id,
                        num_beams=1,
                        num_return_sequences=1,
                        do_sample=False,
                        streamer=streamer,
                    )
                streamer.end()
                finished_at = time.monotonic()

                for row, (index, request, _) in enumerate(group):
                    if request.cancelled:
                        fail(request, RuntimeError("Request cancelled by client"))
                        continue
                    if request.completion_time is None:
                        request.completion_time = finished_at
                    if request.released_at is not None:
                        metrics.SERVICE_TIME.observe(finished_at - request.released_at)
                    metrics.TOKENS_PROCESSED.labels(type="output").inc(request.output_tokens)
                    if request.output_tokens > 1 and request.first_token_time is not None:
                        metrics.TPOT.observe(
                            (request.completion_time - request.first_token_time)
                            / (request.output_tokens - 1)
                        )
                    usage = {
                        "prompt_tokens": request.input_tokens,
                        "completion_tokens": request.output_tokens,
                        "total_tokens": request.input_tokens + request.output_tokens,
                    }
                    results[index] = {
                        "id": f"cmpl-{request.request_id}",
                        "object": "text_completion",
                        "created": int(generation_start_time),
                        "model": self.model_name,
                        "choices": [{
                            "text": "".join(streamer.rows[row].chunks),
                            "index": 0,
                            "finish_reason": "stop" if streamer.finished[row] else "length",
                        }],
                        "usage": usage,
                    }
                    if request.stream:
                        request.emit_final(usage, results[index]["choices"][0]["finish_reason"])
                        request.emit_done()
            except Exception as error:
                for request in requests:
                    fail(request, error)

        metrics.GENERATE_CALLS_PER_RELEASE.observe(calls)
        return results
