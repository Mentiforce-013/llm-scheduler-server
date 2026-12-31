# Running and monitoring inference

[Quick start](../README.md) · [Experiment workspace](https://github.com/infinitedive/LLMQueueBenchmark) · [CLI definitions](../batching_scheduler/utils/config.py)

## Dynamic policy

Use the same prompt set, output limits, model revision and hardware as your baseline. This example names every tier explicitly. Queue sizes below 2, from 2 through 15, and 16 or more select the low, middle and high tiers respectively.

```bash
python -m batching_scheduler --runtime custom --scheduler dynamic \
  --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dynamic-q1 2 --dynamic-q2 16 \
  --dynamic-bs-min 2 --dynamic-bs-mid 16 --dynamic-bs-max 32 \
  --dynamic-timeout-min-ms 2 --dynamic-timeout-mid-ms 12 \
  --dynamic-timeout-max-ms 30 --dynamic-max-wait-ms 150 \
  --host 127.0.0.1 --port 8000
```

The fixed policy’s `--batch-timeout` uses seconds. Dynamic timeout flags use milliseconds. All eligibility checks use a monotonic clock. An active generation call must finish before the server can release more work.

## vLLM runtime

Install the extra in an environment compatible with your accelerator. The server starts a vLLM child process on the loopback interface and forwards requests to it.

```bash
python -m pip install -e ".[vllm]"
python -m batching_scheduler --runtime vllm \
  --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --vllm-host 127.0.0.1 --vllm-port 8001 \
  --vllm-launch-arg=--dtype --vllm-launch-arg=bfloat16 \
  --host 127.0.0.1 --port 8000
```

Wait for `GET /health` to return `status=ok`, `runtime=vllm` and a null scheduler. Confirm `GET /v1/models` lists the intended model. The proxy forwards JSON and streaming response bytes and closes the upstream stream on disconnect. The tests use simulated vLLM responses. Check the actual dtype, memory utilization and launch arguments on the target machine.

For proxy measurements, send completions to port 8000. Scrape the child’s `http://127.0.0.1:8001/metrics` directly for vLLM internals. The parent’s `/metrics` describes the parent process. Its custom engine histograms are inactive in this mode. Document the path and metrics endpoint with each result.

## Reading the metrics

Use `curl -fsS http://127.0.0.1:8000/metrics` for Prometheus text. The following metric names share the prefix `batching_scheduler_`.

| Metric | Meaning |
|---|---|
| `requests_in_flight`, `requests_total{status}`, `request_latency_seconds` | HTTP completions through final response delivery or disconnect. Aborted streams count as errors. |
| `queue_length`, `queue_time_seconds` | Current waiting requests and elapsed time from admission to release. |
| `dynamic_target_batch_size`, `dynamic_current_timeout_ms`, `dynamic_release_reason_total{reason}` | Policy decisions, including releases for a full batch, timeout or maximum wait. |
| `batch_size` | Requests released together by the scheduler. |
| `tensor_batch_size`, `generate_calls_per_release` | Input rows for each attempted model call and calls per scheduler release. Cancelled or invalid rows can reduce these counts. |
| `service_time_seconds` | Per successful request, time from scheduler release to completion of its generation group. |
| `batch_processing_latency_seconds` | Elapsed time for the entire release, including any sequential groups. |
| `time_to_first_token_seconds`, `time_per_output_token_seconds` | Admission to first generated token callback, then mean interval between generated tokens. Text decoding and delivery can add client delay. |
| `tokens_total{type}`, `token_throughput_per_second{type}`, `prompt_truncations_total` | Token counts, rates and number of prompts exceeding 512 input tokens. |
| `gpu_memory_available`, `gpu_utilization_available` | A value of 1 marks a valid sample for the corresponding GPU series. Ignore placeholder zeros when unavailable. |

The GPU thread samples PyTorch allocated, reserved and peak bytes. The unprefixed gauges `gpu_memory_allocated_mb` and `gpu_memory_reserved_mb` use MiB. `gpu_utilization_percent` requires NVML. When device visibility is remapped, confirm NVML and the CUDA device refer to the same physical GPU before correlating utilization.

For counters and histogram sums, compare changes over a run. Restarting the server resets these values. The three queries below give mean requests per release, mean rows per model call, and p95 server request latency.

```promql
rate(batching_scheduler_batch_size_sum[5m]) / rate(batching_scheduler_batch_size_count[5m])
rate(batching_scheduler_tensor_batch_size_sum[5m]) / rate(batching_scheduler_tensor_batch_size_count[5m])
histogram_quantile(0.95, rate(batching_scheduler_request_latency_seconds_bucket[5m]))
```

## Alternate exports and dashboards

- `GET /metrics/json` and `GET /metrics/csv` expose structured registry samples.
- `GET /metrics/summary` returns request, batching, token and GPU counts.
- `GET /metrics/throughput-latency` returns a process snapshot. Percentiles are estimates from cumulative histogram buckets. A null percentile falls in the unbounded overflow bucket. Metadata distinguishes average scheduler release size from average tensor rows per model call.
- `GET /metrics/history?window=300` selects the last five minutes of the custom server’s in-memory history. It collects on batch completion or timeout. The proxy returns HTTP 501 for this endpoint.

For a local GPU monitoring stack, inspect [Compose](../docker-compose.yml) and the [Prometheus configuration](../prometheus.yml) before running `docker compose up -d`. The example publishes the model server on 8000, DCGM exporter on 9400, Prometheus on 9090 and Grafana on 3000. Use an isolated development host and replace the example dashboard password before sharing access. Stop the stack with `docker compose down`.

In Grafana, plot offered load alongside completion rate, queue time, batch sizes, GPU utilization and errors. Use a shared node label for the separate exporter jobs. The client’s request records remain the source for client-observed response times.

## Development

The repository includes [VS Code settings](../.vscode/settings.json), [launch configurations](../.vscode/launch.json) and [tasks](../.vscode/tasks.json). Select the server virtual environment. For command-line development, install `python -m pip install -r requirements-dev.txt` and use `python -m pytest tests/ --cov=batching_scheduler`. The CPU tests exercise streaming, scheduler deadlines and proxy resources without downloading a checkpoint.
