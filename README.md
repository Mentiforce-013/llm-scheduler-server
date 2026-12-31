# Streaming LLM inference with static batching

When a scheduler releases two prompts together, how many times does the model run? This FastAPI server records both the scheduler decision and the input tensor size at each Transformers `generate()` call. You can compare fixed and queue-aware scheduling on the same model, or use a separate vLLM process as a whole-system reference.

[Project and experiment guide](https://github.com/infinitedive/LLMQueueBenchmark) · [Benchmark client](https://github.com/Mentiforce-013/llm-benchmark-client) · [Architecture](ARCHITECTURE_DIAGRAM.md) · [Streaming design](docs/streaming-batching-patch.md) · [Monitoring and operations](docs/operations.md)

## What gets batched?

Both policies preserve arrival order. The server wakes on new work or a deadline chosen by the scheduler.

| Policy | When a batch is ready | Useful experiment |
|---|---|---|
| [Naive](batching_scheduler/schedulers/naive.py) | The queue reaches a fixed size or the oldest request reaches a fixed timeout. | Sweep the timeout with a fixed size limit. |
| [Dynamic](batching_scheduler/schedulers/dynamic.py) | Queue depth selects one of three size and timeout pairs. The oldest request also has a wait threshold. | Measure how often each release reason occurs as load rises. |

The [executor](batching_scheduler/engine/batch_processor.py) groups consecutive prompts with equal output limits and special-token settings. It left-pads their inputs, generates one tensor batch and [routes each token row](batching_scheduler/engine/batch_streamer.py) to the correct response. New arrivals wait for the active batch to finish. A scheduler deadline cannot interrupt active generation.

| One scheduler release | Input rows per model call | Calls |
|---|---|---:|
| Two requests, both with `max_tokens=3` | 2 | 1 |
| Three requests with limits 1, 2, 1 | 1, 1, 1 | 3 |

These examples are covered by [CPU regression tests](tests/test_batch_streaming.py). The [timing tests](tests/test_server_timing.py) exercise scheduler wakeups.

## Check batching on CPU

From the repository root, use Python 3.10+ in a dedicated environment. The tests include a tiny, randomly initialized GPT-2 model and require no model download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q tests/test_batch_streaming.py
python -m pytest -q
```

For PowerShell, use `. .\.venv\Scripts\Activate.ps1` to activate the environment. The CPU check has been exercised with PyTorch 2.8.0 and Transformers 4.56.1.

## Running the server

The custom runtime uses CUDA by default. Use `--device cpu` for CPU inference. The model argument accepts a local Transformers directory or a model identifier, which may download weights on first start. Optional extras include `.[gpu]` for NVML telemetry and `.[download]` for environments using `hf_transfer`.

```bash
python -m batching_scheduler --runtime custom --scheduler naive \
  --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --max-batch-size 32 --batch-timeout 0.1 --host 127.0.0.1 --port 8000
```

In another terminal, verify the active model and policy, then send a streaming request.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","max_tokens":16,"stream":true}'
```

Expect text events, a final chunk with token counts and a finish reason, then `data: [DONE]`. Set `stream` to `false` for a single JSON response. The custom interface supports one text prompt per request, greedy decoding and a 512-token input limit. Its tokenizer records truncations in Prometheus. Pin both `--model-revision` and `--tokenizer-revision` when comparing runs.

## Verify inputs before comparing schedulers

The benchmark client renders chat templates once. For preformatted prompts, send `"add_special_tokens": false` to avoid adding another beginning-of-sequence token. Raw text defaults to `true`. Custom decoding accepts `temperature=0` or an omitted temperature. A nonzero temperature is rejected. A model can immediately emit EOS and finish with one generated ID and no visible text. The benchmark treats this as a failed request.

`POST /v1/tokenize` accepts the same text prompt and special-token flag. It returns `tokens` and `count` before truncation. The managed vLLM gateway forwards this check to its child’s `/tokenize` endpoint and forwards completion settings unchanged. The [client preflight](https://github.com/Mentiforce-013/llm-benchmark-client/pull/3) compares input IDs and checks each response before the timed sweep.

For an A/B test, restart with `--scheduler dynamic`, keep the model and load trace fixed and compare [queue time, model batch sizes and request latency](docs/operations.md#reading-the-metrics). For the [optional vLLM runtime](docs/operations.md#vllm-runtime), install `.[vllm]` in a compatible environment.
