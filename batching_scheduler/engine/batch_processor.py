import time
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
        Processes a batch of inference requests.

        Args:
            batch: A list of request objects. Each request is expected
                   to have a "prompt" key in its `request_data`.

        Returns:
            A list of response dictionaries, each containing the generated text.
        """
        if any(request.stream for request in batch):
            return self._process_batch_streaming(batch)

        return self._process_batch_non_streaming(batch)

    def _process_batch_non_streaming(self, batch: List[Request]) -> List[Dict[str, Any]]:
        """Original batched generation path for non-streaming requests."""
        generation_start_time = time.time()
        prompts = [req.request_data["prompt"] for req in batch]

        # Tokenize and pad the batch
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,  # A reasonable max length
        )

        # Track input tokens
        input_token_count = inputs["input_ids"].numel()
        metrics.TOKENS_PROCESSED.labels(type="input").inc(input_token_count)

        # Move inputs to the same device as the model
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Record time to first token (approximated as start of generation)
        first_token_time = time.time()

        # Generate outputs
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,  # Configurable generation parameter
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Calculate generation metrics
        generation_end_time = time.time()
        generation_duration = generation_end_time - generation_start_time

        # Track output tokens (total outputs - inputs)
        output_token_count = outputs.numel() - input_token_count
        metrics.TOKENS_PROCESSED.labels(type="output").inc(output_token_count)

        # Calculate TPOT (Time Per Output Token)
        if output_token_count > 0:
            tpot = generation_duration / output_token_count
            metrics.TPOT.observe(tpot)

        # Decode and format the results
        decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        results = []
        tokens_per_request = output_token_count // len(batch) if len(batch) > 0 else 0

        for i, output_text in enumerate(decoded_outputs):
            # Remove the original prompt from the output
            generated_text = output_text[len(prompts[i]):]

            # Store token counts and timing in request
            batch[i].first_token_time = first_token_time
            batch[i].completion_time = generation_end_time
            batch[i].input_tokens = inputs["input_ids"][i].shape[0]
            batch[i].output_tokens = tokens_per_request

            # Record TTFT for this request
            ttft = first_token_time - batch[i].arrival_time
            metrics.TTFT.observe(ttft)

            results.append({
                "id": f"cmpl-{batch[i].request_id}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.model_name,
                "choices": [{
                    "text": generated_text.strip(),
                    "index": 0,
                    "finish_reason": "length"  # or "stop"
                }],
                "usage": {
                    "prompt_tokens": batch[i].input_tokens,
                    "completion_tokens": batch[i].output_tokens,
                    "total_tokens": batch[i].input_tokens + batch[i].output_tokens
    }
})

        return results

    def _process_batch_streaming(self, batch: List[Request]) -> List[Dict[str, Any]]:
        """Static batched generation with per-row streaming.

        Preserve FCFS order by splitting only at changes in max_tokens.
        Equal-limit requests (including benchmark traffic) share one model call.
        The caller already runs this method in a worker thread.
        """
        from itertools import groupby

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

        for limit, members in groupby(active, key=lambda item: item[2]):
            group = list(members)
            requests = [item[1] for item in group]
            try:
                encoded = self.tokenizer(
                    [request.request_data.get("prompt", "") for request in requests],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                for request, mask in zip(requests, encoded["attention_mask"]):
                    request.input_tokens = int(mask.sum().item())
                    metrics.TOKENS_PROCESSED.labels(type="input").inc(request.input_tokens)
                encoded = {key: value.to(self.device) for key, value in encoded.items()}

                eos_token_id = self.model.generation_config.eos_token_id
                streamer = BatchTextStreamer(self.tokenizer, requests, eos_token_id)
                generation_start_time = time.time()
                with torch.inference_mode():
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

                for row, (index, request, _) in enumerate(group):
                    if request.cancelled:
                        fail(request, RuntimeError("Request cancelled by client"))
                        continue
                    if request.completion_time is None:
                        request.completion_time = time.time()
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
                        request.emit_final(usage)
                        request.emit_done()
            except Exception as error:
                for request in requests:
                    fail(request, error)

        return results
