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

