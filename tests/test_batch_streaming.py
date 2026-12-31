"""Offline CPU regression tests."""
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from batching_scheduler.engine.batch_processor import BatchProcessor
from batching_scheduler.server.request import Request
from batching_scheduler.utils import metrics


class TinyTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompts, **kwargs):
        assert isinstance(prompts, list), "Inference must tokenize a batch"
        assert kwargs["padding"]
        rows = [[6] * min(len(prompt.split()), kwargs["max_length"]) for prompt in prompts]
        width = max(map(len, rows))
        assert self.padding_side == "left"
        return {
            "input_ids": torch.tensor([[0] * (width - len(row)) + row for row in rows]),
            "attention_mask": torch.tensor(
                [[0] * (width - len(row)) + [1] * len(row) for row in rows]
            ),
        }

    def decode(self, ids, **kwargs):
        words = {3: "A ", 4: "B ", 5: "C ", 6: "prompt ", 7: "D "}
        return "".join(words.get(int(token), "") for token in ids)


class ScriptedModel:
    device = torch.device("cpu")
    name_or_path = "test-model"
    generation_config = SimpleNamespace(eos_token_id=2)

    def __init__(self):
        self.calls = []
        self.failure = False
        self.cancel = None

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.failure:
            raise RuntimeError("generation failed")
        streamer = kwargs["streamer"]
        inputs = kwargs["input_ids"]
        streamer.put(inputs.cpu())
        if inputs.shape[0] == 2:
            steps = [[3, 4], [2, 5], [0, 2]]
        else:
            steps = [[3]] * kwargs["max_new_tokens"]
        for step in steps[:kwargs["max_new_tokens"]]:
            streamer.put(torch.tensor(step))
            if self.cancel:
                self.cancel.cancelled = True
        streamer.end()


def make_processor(model=None):
    model = model if model is not None else ScriptedModel()
    manager = SimpleNamespace(
        get_model=lambda: model,
        get_tokenizer=lambda: TinyTokenizer(),
    )
    return BatchProcessor(manager), model


def request(prompt="one", limit=3, stream=True):
    return Request({"prompt": prompt, "max_tokens": limit, "stream": stream})


def events(req):
    items = []
    while not req.stream_queue.empty():
        items.append(req.stream_queue.get_nowait())
    return items


def test_streaming_reaches_model_as_one_tensor_batch_and_routes_rows():
    processor, model = make_processor()
    batch = [request("one"), request("two words")]
    result = processor.process_batch(batch)

    assert len(model.calls) == 1
    assert model.calls[0]["input_ids"].shape == (2, 2)
    assert model.calls[0]["input_ids"].tolist() == [[0, 6], [6, 6]]
    assert [item["choices"][0]["text"] for item in result] == ["A ", "B C "]
    assert [req.input_tokens for req in batch] == [1, 2]
    assert [req.output_tokens for req in batch] == [2, 3]  # EOS, but no later padding
    for req, expected in zip(batch, ["A ", "B C "]):
        emitted = events(req)
        assert "".join(ev.text for ev in emitted if ev.kind == "delta") == expected
        assert [ev.kind for ev in emitted][-2:] == ["final", "done"]
        assert req.first_token_time is not None


def test_immediate_eos_counts_one_id_and_does_not_swallow_neighbor():
    class EarlyStop(ScriptedModel):
        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            stream = kwargs["streamer"]
            stream.put(kwargs["input_ids"])
            for step in ([2, 4], [0, 5], [0, 2]):
                stream.put(torch.tensor(step))
            stream.end()

    processor, _ = make_processor(EarlyStop())
    rows = [request(), request("two words")]
    result = processor.process_batch(rows)
    assert [r["choices"][0]["text"] for r in result] == ["", "B C "]
    assert [r["usage"]["completion_tokens"] for r in result] == [1, 3]
    terminal, done = events(rows[0])
    assert (terminal.kind, terminal.finish_reason, done.kind) == ("final", "stop", "done")
    assert terminal.usage["completion_tokens"] == 1


def test_mixed_special_token_policies_do_not_share_tokenization():
    processor, model = make_processor()
    processor.tokenizer = Mock(wraps=processor.tokenizer)
    processor.tokenizer.pad_token_id = 0
    rows = [request(), request(), request()]
    rows[1].request_data["add_special_tokens"] = False
    processor.process_batch(rows)
    assert [call.kwargs["add_special_tokens"] for call in processor.tokenizer.call_args_list] == [True, False, True]
    assert len(model.calls) == 3


def test_mixed_limits_split_contiguously_without_reordering():
    processor, model = make_processor()
    batch = [request(limit=1), request(limit=2), request(limit=1)]
    result = processor.process_batch(batch)
    assert [call["max_new_tokens"] for call in model.calls] == [1, 2, 1]
    assert [item["usage"]["completion_tokens"] for item in result] == [1, 2, 1]
    assert all(item["choices"][0]["finish_reason"] == "length" for item in result)


def test_cancelled_and_invalid_requests_keep_result_alignment():
    processor, model = make_processor()
    batch = [request(), request(limit=0), request()]
    batch[0].cancelled = True
    result = processor.process_batch(batch)
    assert result[:2] == [{}, {}]
    assert result[2]["id"] == "cmpl-" + batch[2].request_id
    assert model.calls[0]["input_ids"].shape[0] == 1
    for req in batch[:2]:
        assert req.error is not None
        assert [ev.kind for ev in events(req)] == ["error", "done"]


def test_generation_failure_terminates_every_stream():
    processor, model = make_processor()
    model.failure = True
    batch = [request(), request()]
    assert processor.process_batch(batch) == [{}, {}]
    for req in batch:
        assert isinstance(req.error, RuntimeError)
        assert [ev.kind for ev in events(req)] == ["error", "done"]


def test_cancellation_during_generation_does_not_break_other_row():
    processor, model = make_processor()
    batch = [request(), request()]
    model.cancel = batch[0]
    result = processor.process_batch(batch)
    assert result[0] == {}
    assert result[1]["choices"][0]["text"] == "B C "
    assert events(batch[0])[-1].kind == "done"


def test_mixed_streaming_and_nonstreaming_requests_share_generation():
    processor, model = make_processor()
    batch = [request(), request(stream=False)]
    result = processor.process_batch(batch)
    assert len(model.calls) == 1
    assert result[1]["choices"][0]["text"] == "B C "
    assert events(batch[1]) == []


def test_real_huggingface_generate_preserves_batch_dimension_offline():
    # Random tiny model: no downloads, credentials, or GPU required.
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=16, n_positions=32, n_embd=16, n_layer=1, n_head=2,
        bos_token_id=1, eos_token_id=None, pad_token_id=0,
    )).eval()
    model.name_or_path = "offline-tiny-gpt2"
    model.generate = Mock(wraps=model.generate)
    processor, _ = make_processor(model)
    batch = [request("one"), request("two words")]
    result = processor.process_batch(batch)
    assert all(req.error is None for req in batch)
    assert model.generate.call_count == 1
    assert model.generate.call_args.kwargs["input_ids"].shape == (2, 2)
    assert [item["usage"]["completion_tokens"] for item in result] == [3, 3]

def test_json_uses_per_row_limits_and_reports_actual_tensor_shapes():
    processor, model = make_processor()
    batch = [
        request("word " * 513, limit=3, stream=False),
        request("short", limit=3, stream=False),
        request("last", limit=1, stream=False),
    ]
    clipped = metrics.PROMPT_TRUNCATIONS._value.get()
    calls = metrics.GENERATE_CALLS_PER_RELEASE._sum.get()
    rows = metrics.TENSOR_BATCH_SIZE._sum.get()
    result = processor.process_batch(batch)
    assert [r["usage"]["prompt_tokens"] for r in result] == [512, 1, 1]
    assert [r["usage"]["completion_tokens"] for r in result] == [2, 3, 1]
    assert [call["input_ids"].shape[0] for call in model.calls] == [2, 1]
    assert metrics.PROMPT_TRUNCATIONS._value.get() == clipped + 1
    assert metrics.GENERATE_CALLS_PER_RELEASE._sum.get() == calls + 2
    assert metrics.TENSOR_BATCH_SIZE._sum.get() == rows + 3
