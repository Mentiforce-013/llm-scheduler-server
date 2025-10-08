# Batching Scheduler

A highly extendable Python batching scheduler for machine learning inference, inspired by vLLM server mechanics.

## Overview

This project provides a production-ready batching scheduler system designed for efficient ML model inference. It features a modular architecture, a pluggable scheduler system, and deep integration with Hugging Face Transformers.

The system consists of two main components:
- **llm-scheduler-server**: Multi-mode inference server with comprehensive monitoring
- **llm-benchmark-client**: Benchmark harness for load testing and performance analysis

The architecture follows a clean client-server separation where the client handles workload generation, request patterns, and result analysis, while the server focuses on request processing, batching, and inference execution.

## Features

- **Multi-Mode Server Architecture**: Supports three deployment modes:
  - **Custom BatchingServer**: Full control over scheduling and batching logic
  - **Embedded vLLM**: Direct vLLM integration with AsyncLLMEngine
  - **vLLM Proxy/Spawn**: External vLLM server with proxy forwarding
- **vLLM-Compatible API**: FastAPI-based server with OpenAI-compatible endpoints
- **Extensible Scheduler System**: Easily add new scheduling algorithms (currently supports naive FCFS)
- **Hugging Face Integration**: Load and serve any model from the Hugging Face Hub
- **High Performance**: Asynchronous processing, dynamic batching, and performance optimizations
- **Production-Ready**: Comprehensive monitoring, structured logging, metrics, and health checks

## Getting Started

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/batching-scheduler.git
   cd batching-scheduler
   ```

2. Create a virtual environment (recommended):

   **Option A: Using venv**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

   **Option B: Using Conda/Miniconda**
   ```bash
   conda create -n batching_scheduler python=3.10
   conda activate batching_scheduler
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. For development, install additional tools:
   ```bash
   pip install -r requirements-dev.txt
   ```

### Running the Server

The server supports three deployment modes:

**1. Custom BatchingServer (Default)**
```bash
python -m batching_scheduler.server \
  --scheduler naive \
  --model-name microsoft/DialoGPT-medium \
  --max-batch-size 32 \
  --batch-timeout 100
```

**2. Embedded vLLM**
```bash
python -m batching_scheduler.server \
  --scheduler vllm \
  --vllm-mode embed \
  --model-name microsoft/DialoGPT-medium
```

**3. vLLM Proxy Mode (External vLLM)**
```bash
# Start external vLLM server first
python -m vllm.entrypoints.openai.api_server \
  --model microsoft/DialoGPT-medium \
  --port 8001

# Start proxy server
python -m batching_scheduler.server \
  --scheduler vllm \
  --vllm-mode proxy \
  --vllm-base-url http://localhost:8001
```

**4. vLLM Spawn Mode (Auto-start vLLM)**
```bash
python -m batching_scheduler.server \
  --scheduler vllm \
  --vllm-mode spawn \
  --model-name microsoft/DialoGPT-medium \
  --vllm-host 127.0.0.1 \
  --vllm-port 8001
```

## Architecture

The batching scheduler follows a modular architecture with clear separation of concerns and supports multiple deployment modes:

### Multi-Mode Server Architecture

**1. Custom BatchingServer Mode**
- **Server Layer** (`batching_scheduler/server/`): FastAPI-based HTTP server with custom scheduling
- **Scheduler Layer** (`batching_scheduler/schedulers/`): Pluggable scheduling algorithms (currently supports naive FCFS)
- **Engine Layer** (`batching_scheduler/engine/`): Model management and batch processing logic
- **Utils Layer** (`batching_scheduler/utils/`): Configuration, logging, metrics, and GPU monitoring

**2. Embedded vLLM Mode**
- **VLLMServer**: Direct integration with vLLM's AsyncLLMEngine
- **Streaming API**: Full vLLM streaming capabilities with telemetry instrumentation
- **Unified Metrics**: Combined application and GPU metrics in single endpoint

**3. vLLM Proxy/Spawn Mode**
- **Proxy Layer**: HTTP proxy forwarding to external vLLM server
- **Spawn Manager**: Automatic vLLM subprocess management
- **Metrics Correlation**: Application-level metrics with vLLM server integration

### Request Flow
- **Custom Mode**: `HTTP POST → Request Object → Scheduler Queue → Batch Formation → Model Inference → Response`
- **vLLM Modes**: `HTTP POST → vLLM Engine → Streaming Response → Metrics Collection`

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

The server provides metrics in multiple formats:

```bash
# Prometheus text format (for Prometheus scraping)
curl http://localhost:8000/metrics

# JSON format (for programmatic access)
curl http://localhost:8000/metrics/json

# CSV format (for spreadsheets and data analysis)
curl http://localhost:8000/metrics/csv > metrics.csv

# Summary format (aggregated key stats)
curl http://localhost:8000/metrics/summary

# Health check
curl http://localhost:8000/health
```

**Metrics Export Formats:**

- **`/metrics`** - Prometheus text format (default for monitoring)
- **`/metrics/json`** - Structured JSON with all metrics grouped by name
- **`/metrics/csv`** - CSV export with headers for Excel/analysis tools
- **`/metrics/summary`** - Simplified JSON with key aggregated statistics
- **`/metrics/throughput-latency`** - Correlated throughput & latency data for performance curves
- **`/metrics/history`** - Time-series metrics history with configurable time windows

### GPU Monitoring Architecture

The server uses a **three-tier approach** to metrics collection, designed to minimize impact on inference performance:

#### Tier 1: Application Metrics (In-Process) ✅

Collected directly in the inference server's critical path:
- Request latency, TTFT, TPOT
- Throughput (requests/sec, tokens/sec)
- Batch sizes, queue length
- Token counts

**Why in-process**: These metrics require application context (request IDs, batch timing) only available in the server.

**Performance**: ~50-200 nanoseconds per metric update (negligible overhead)

**Exposed**: `http://localhost:8000/metrics`

#### Tier 2: PyTorch GPU Memory (Background Thread) ⚠️

Lightweight GPU memory stats collected in a separate thread:
- `torch.cuda.memory_allocated()`
- `torch.cuda.memory_reserved()`
- `torch.cuda.max_memory_allocated()`

**Why background thread**: These calls can block for 100-500μs. Running in a separate thread prevents blocking the main event loop.

**Configuration**:
```bash
# Adjust polling interval (default: 1.0 second)
export BATCHING_GPU_MONITORING_INTERVAL=2.0
```

**Performance**: Zero impact on critical path (runs in parallel)

**Exposed**: `http://localhost:8000/metrics` (same endpoint, joined with app metrics)

#### Tier 3: Comprehensive GPU Metrics (Sidecar) 🎯

For production deployments, use **NVIDIA DCGM Exporter** as a sidecar container:

**Metrics provided**:
- GPU utilization (SM, memory, tensor cores)
- Power consumption and temperature
- Memory bandwidth utilization
- PCIe/NVLink throughput
- ECC errors and XID errors
- Clock frequencies

**Deployment**: See [Docker Compose Example](#docker-compose-deployment)

**Exposed**: `http://localhost:9400/metrics` (separate endpoint)

**Why sidecar**: DCGM provides production-grade GPU telemetry without modifying application code.

#### Joining App-Level and GPU-Level Metrics

Use Prometheus to correlate metrics across tiers:

```promql
# P95 request latency correlated with GPU utilization
histogram_quantile(0.95, rate(batching_scheduler_request_latency_seconds_bucket[1m]))
and on(instance)
DCGM_FI_DEV_GPU_UTIL

# Token throughput vs GPU memory usage
rate(batching_scheduler_tokens_total{type="output"}[1m])
and on(instance)
(DCGM_FI_DEV_FB_USED / DCGM_FI_DEV_FB_FREE * 100)

# Batch size vs GPU power consumption
avg_over_time(batching_scheduler_batch_size_sum[1m])
and on(instance)
DCGM_FI_DEV_POWER_USAGE
```

### Time-Series Metrics History

The server provides event-driven metrics history collection with the `/metrics/history` endpoint:

```bash
# Get last 5 minutes of history
curl "http://localhost:8000/metrics/history?window=300"

# Get all available history
curl "http://localhost:8000/metrics/history"
```

**Response format**:
```json
{
  "data_points": [
    {
      "timestamp": 1728198765.123,
      "throughput": {
        "tokens_per_second_input": 120,
        "tokens_per_second_output": 150,
        "requests_in_flight": 3
      },
      "latency": {
        "request": {"count": 42, "sum": 18.9, "average": 0.45},
        "ttft": {"count": 42, "sum": 5.04, "average": 0.12},
        "tpot": {"count": 42, "sum": 0.42, "average": 0.01}
      },
      "percentiles": {
        "request_latency": {"p50": 0.42, "p95": 0.65, "p99": 0.92},
        "ttft": {"p50": 0.11, "p95": 0.15, "p99": 0.18},
        "tpot": {"p50": 0.009, "p95": 0.012, "p99": 0.015}
      },
      "metadata": {
        "queue_length": 2,
        "batch_size_avg": 4.2
      },
      "collection_trigger": "batch_completion"
    }
  ],
  "count": 1000,
  "buffer_size": 1000,
  "buffer_max_size": 1000
}
```

**Collection strategy**: Hybrid event-driven + timeout
- Collects immediately after batch processing (low latency)
- Falls back to timeout if idle (captures zero throughput periods)
- Configurable buffer size and collection interval

**Configuration**:
```bash
export BATCHING_METRICS_HISTORY_ENABLED=true      # Enable/disable
export BATCHING_METRICS_HISTORY_SIZE=1000         # Max data points
export BATCHING_METRICS_HISTORY_INTERVAL=5.0      # Max seconds between collections
```

### Docker Compose Deployment

Deploy the complete monitoring stack with Docker Compose:

```bash
# Start all services (server + DCGM + Prometheus + Grafana)
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f llm-server
docker-compose logs -f dcgm-exporter

# Access services
# - LLM Server: http://localhost:8000
# - Prometheus: http://localhost:9090
# - Grafana: http://localhost:3000 (admin/admin)
# - DCGM Exporter: http://localhost:9400/metrics

# Stop all services
docker-compose down
```

**Services included**:
1. **llm-server** - Main inference server (port 8000)
2. **dcgm-exporter** - NVIDIA GPU metrics (port 9400)
3. **prometheus** - Metrics aggregation (port 9090)
4. **grafana** - Visualization dashboards (port 3000)

**Prometheus configuration** (`prometheus.yml`):
```yaml
scrape_configs:
  # Application-level metrics
  - job_name: 'llm-inference-app'
    static_configs:
      - targets: ['llm-server:8000']
        labels:
          service: 'llm-inference'
          tier: 'application'

  # GPU-level metrics
  - job_name: 'llm-inference-gpu'
    static_configs:
      - targets: ['dcgm-exporter:9400']
        labels:
          service: 'llm-inference'
          tier: 'infrastructure'
```

### Plotting Throughput-Latency Curves

To generate throughput vs. latency performance curves:

```python
import requests
import time
import matplotlib.pyplot as plt

# Collect data points under different loads
data_points = []

for duration in range(60):  # Collect for 60 seconds
    response = requests.get('http://localhost:8000/metrics/throughput-latency')
    data = response.json()

    data_points.append({
        'throughput': data['throughput']['tokens_per_second_output'],
        'latency_p50': data['percentiles']['request_latency']['p50'],
        'latency_p95': data['percentiles']['request_latency']['p95'],
        'latency_p99': data['percentiles']['request_latency']['p99'],
        'ttft_p95': data['percentiles']['ttft']['p95'],
        'queue_length': data['metadata']['queue_length']
    })
    time.sleep(1)

# Plot throughput vs latency
throughputs = [d['throughput'] for d in data_points]
latencies_p95 = [d['latency_p95'] for d in data_points]

plt.figure(figsize=(10, 6))
plt.scatter(throughputs, latencies_p95)
plt.xlabel('Throughput (tokens/sec)')
plt.ylabel('P95 Latency (seconds)')
plt.title('Throughput vs. P95 Latency')
plt.grid(True)
plt.show()
```

**Key metrics for performance analysis:**
- **X-axis (Throughput)**: `throughput.tokens_per_second_output`
- **Y-axis (Latency)**: `percentiles.request_latency.p50/p95/p99`
- **Additional dimensions**: TTFT, TPOT, queue length

### Grafana Dashboard

Consider monitoring these key metrics in your dashboard:
- **Latency Panel**: TTFT (p50, p95, p99), TPOT, Request Latency
- **Throughput Panel**: Requests/sec, Input tokens/sec, Output tokens/sec
- **Resource Panel**: GPU Memory (allocated, reserved, peak), Queue Length
- **Reliability Panel**: Success rate, Error rate, Requests in flight

## Usage

### Server Modes Overview

Choose the appropriate server mode based on your requirements:

- **Custom BatchingServer**: Full control over scheduling, batching policies, and model management
- **Embedded vLLM**: Leverage vLLM's continuous batching with custom telemetry
- **vLLM Proxy**: Use existing vLLM server with enhanced monitoring and metrics
- **vLLM Spawn**: Automatic vLLM server management with integrated monitoring

### Making Inference Requests

Send POST requests to `/v1/completions` with an OpenAI-compatible format:

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Once upon a time",
    "max_tokens": 128,
    "stream": true
  }'
```

**Response format (non-streaming):**
```json
{
  "choices": [{
    "text": "in a faraway land...",
    "finish_reason": "stop"
  }]
}
```

**Response format (streaming):**
```
data: {"choices": [{"text": " in", "finish_reason": null}]}
data: {"choices": [{"text": " a", "finish_reason": null}]}
data: {"choices": [{"text": " faraway", "finish_reason": null}]}
data: [DONE]
```

## Development

### IDE Setup

This project includes VS Code configuration for an optimal development experience:

**Recommended Extensions** (auto-suggested when you open the project):
- **Python** - Core Python support
- **Pylance** - Fast, feature-rich language server
- **Black Formatter** - Code formatting
- **Ruff** - Fast Python linter
- **Thunder Client / REST Client** - API testing
- **GitLens** - Enhanced Git integration

Install all recommended extensions:
```bash
# VS Code will prompt you, or open the Extensions panel and search for "@recommended"
```

**Pre-configured Features:**
- Auto-formatting on save (Black, 88 char line length)
- Import sorting (isort, Black-compatible)
- Type checking (Pylance, basic mode)
- Test discovery and execution
- Debug configurations for server and tests
- Custom tasks (test, lint, format)

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=batching_scheduler --cov-report=html

# Run specific test file
python -m pytest tests/test_metrics.py -v

# Run tests in VS Code: Use Testing panel or Ctrl+Shift+P → "Test: Run All Tests"
```

### Code Quality

```bash
# Format code
black batching_scheduler/ tests/

# Sort imports
isort batching_scheduler/ tests/

# Lint
ruff check batching_scheduler/ tests/

# Type check
mypy batching_scheduler/

# Run all quality checks (via VS Code task)
# Ctrl+Shift+P → "Tasks: Run Task" → "Full Quality Check"
```

### Debugging

VS Code launch configurations are included:
- **Python: FastAPI Server** - Debug the server with breakpoints
- **Python: Current File** - Debug the currently open Python file
- **Python: Pytest Current File** - Debug tests in the current file
- **Python: All Tests** - Debug all tests

Press `F5` or use the Debug panel.

