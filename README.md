# Batching Scheduler

A highly extendable Python batching scheduler for machine learning inference, inspired by vLLM server mechanics.

## Overview

This project provides a production-ready batching scheduler system designed for efficient ML model inference. It features a modular architecture, a pluggable scheduler system, and deep integration with Hugging Face Transformers.

## Features

- **vLLM-Compatible Server**: FastAPI-based server with OpenAI-compatible endpoints.
- **Extensible Scheduler System**: Easily add new scheduling algorithms.
- **Hugging Face Integration**: Load and serve any model from the Hugging Face Hub.
- **High Performance**: Asynchronous processing, dynamic batching, and performance optimizations.
- **Production-Ready**: Comes with configuration management, structured logging, metrics, and health checks.

## Getting Started

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/batching-scheduler.git
   cd batching-scheduler
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Server

```bash
python -m batching_scheduler.server \
  --scheduler naive \
  --model-name microsoft/DialoGPT-medium \
  --max-batch-size 32 \
  --batch-timeout 100
```

## Architecture

The batching scheduler follows a modular architecture with clear separation of concerns:

- **Server Layer** (`batching_scheduler/server/`): FastAPI-based HTTP server handling incoming requests
- **Scheduler Layer** (`batching_scheduler/schedulers/`): Pluggable scheduling algorithms (currently supports naive FCFS)
- **Engine Layer** (`batching_scheduler/engine/`): Model management and batch processing logic
- **Utils Layer** (`batching_scheduler/utils/`): Configuration, logging, metrics, and GPU monitoring

Request flow: `HTTP POST → Request Object → Scheduler Queue → Batch Formation → Model Inference → Response`

## Monitoring & Metrics

The server exposes Prometheus metrics at the `/metrics` endpoint for comprehensive observability.

### Available Metrics

#### Request-Level Metrics
- `batching_scheduler_requests_in_flight` (Gauge) - Number of requests currently being processed or queued
- `batching_scheduler_requests_total` (Counter) - Total requests processed, labeled by status (success/error)
- `batching_scheduler_request_latency_seconds` (Histogram) - End-to-end request processing latency

#### Batch-Level Metrics
- `batching_scheduler_batch_size` (Histogram) - Number of requests per batch
- `batching_scheduler_batch_processing_latency_seconds` (Histogram) - Batch processing duration

#### Scheduler Metrics
- `batching_scheduler_queue_length` (Gauge) - Current queue depth

#### Token-Level Metrics (LLM-Specific)
- `batching_scheduler_time_to_first_token_seconds` (Histogram) - **TTFT**: Time from request arrival to first token generation
- `batching_scheduler_time_per_output_token_seconds` (Histogram) - **TPOT**: Average time per output token
- `batching_scheduler_tokens_total` (Counter) - Total tokens processed, labeled by type (input/output)
- `batching_scheduler_token_throughput_per_second` (Gauge) - Current token processing rate, labeled by type

#### GPU Memory Metrics (CUDA only)
- `batching_scheduler_gpu_memory_allocated_bytes` (Gauge) - Current GPU memory allocated by PyTorch
- `batching_scheduler_gpu_memory_reserved_bytes` (Gauge) - Current GPU memory reserved by PyTorch
- `batching_scheduler_gpu_memory_peak_bytes` (Gauge) - Peak GPU memory allocated since server start

### Example Prometheus Queries

```promql
# Average TTFT over last 5 minutes
rate(batching_scheduler_time_to_first_token_seconds_sum[5m]) / rate(batching_scheduler_time_to_first_token_seconds_count[5m])

# Token throughput (tokens/sec)
batching_scheduler_token_throughput_per_second{type="output"}

# GPU memory utilization percentage (assuming 16GB GPU)
(batching_scheduler_gpu_memory_allocated_bytes / (16 * 1024^3)) * 100

# Request success rate
rate(batching_scheduler_requests_total{status="success"}[5m]) / rate(batching_scheduler_requests_total[5m])

# P95 batch processing latency
histogram_quantile(0.95, rate(batching_scheduler_batch_processing_latency_seconds_bucket[5m]))
```

### Accessing Metrics

```bash
# View raw Prometheus metrics
curl http://localhost:8000/metrics

# Health check
curl http://localhost:8000/health
```

### Grafana Dashboard

Consider monitoring these key metrics in your dashboard:
- **Latency Panel**: TTFT (p50, p95, p99), TPOT, Request Latency
- **Throughput Panel**: Requests/sec, Input tokens/sec, Output tokens/sec
- **Resource Panel**: GPU Memory (allocated, reserved, peak), Queue Length
- **Reliability Panel**: Success rate, Error rate, Requests in flight

## Usage

### Making Inference Requests

Send POST requests to `/v1/completions` with an OpenAI-compatible format:

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Once upon a time"
  }'
```

Response format:
```json
{
  "generated_text": "in a faraway land..."
}
```

