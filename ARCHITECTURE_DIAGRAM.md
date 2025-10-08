# Architecture Diagram: Client-Server Separation

```
┌─────────────────────────────────────────────────────────────────────┐
│                     CLIENT (llm-benchmark-client)                   │
│                    Benchmark Harness & Analysis                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌──────────────────┐     ┌──────────────────┐                     │
│  │ Workload         │     │ Arrival Pattern  │                     │
│  │ Generator        │────▶│ Generator        │                     │
│  │                  │     │ (Poisson/Closed) │                     │
│  │ • WikiText       │     └────────┬─────────┘                     │
│  │ • LAMBADA        │              │                               │
│  │ • Demo/Short/Long│              ▼                               │
│  │ • File-based     │     ┌──────────────────┐                     │
│  └──────────────────┘     │  HTTP Client     │                     │
│                            │  (VLLMClient)    │                     │
│                            │                  │                     │
│                            │ • Send requests  │                     │
│                            │ • Stream tokens  │                     │
│                            │ • Measure TTFT   │                     │
│                            │ • Track latency  │                     │
│                            └────────┬─────────┘                     │
│                                     │                               │
│  ┌──────────────────┐              │                               │
│  │ Metrics Scraper  │              │                               │
│  │ (Telemetry)      │              │                               │
│  │                  │              │                               │
│  │ • MetricsPoller  │              │                               │
│  │ • Parse KV cache │              │                               │
│  │ • GPUPeakWatcher │              │                               │
│  └────────┬─────────┘              │                               │
│           │                        │                               │
│           ▼                        ▼                               │
│  ┌────────────────────────────────────────┐                       │
│  │     Result Collector & Analyzer        │                       │
│  │                                        │                       │
│  │  • RequestRecord (per-request data)    │                       │
│  │  • Compute percentiles, CDFs           │                       │
│  │  • Generate plots & reports            │                       │
│  │  • Export CSV/JSON/Markdown            │                       │
│  └────────────────────────────────────────┘                       │
│                                                                     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           │ HTTP/HTTPS
                           │ (OpenAI-compatible API)
                           │
┌──────────────────────────┴──────────────────────────────────────────┐
│                    SERVER (llm-scheduler-server)                    │
│                   Inference & Batch Optimization                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │               FastAPI Endpoints                              │   │
│  │  POST /v1/completions   GET /metrics   GET /health          │   │
│  │  GET /metrics/json   GET /metrics/csv   GET /metrics/history │   │
│  └───────────────────────────┬─────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │           Server Architecture (Multi-Mode)                   │  │
│  │                                                               │  │
│  │  ┌────────────────┐         ┌────────────────┐              │  │
│  │  │ BatchingServer │         │  VLLMServer    │              │  │
│  │  │ (Custom)       │         │  (vLLM Embed)  │              │  │
│  │  │                │         │                │              │  │
│  │  │ • Request Queue│         │ • AsyncLLMEngine│             │  │
│  │  │ • Scheduler    │         │ • Streaming API│              │  │
│  │  │ • BatchProc    │         │ • Direct vLLM  │              │  │
│  │  │ • ModelManager │         │ • Telemetry    │              │  │
│  │  └────────────────┘         └────────────────┘              │  │
│  │         │                           │                        │  │
│  │         └───────────┬───────────────┘                        │  │
│  │                     │                                        │  │
│  │                     ▼                                        │  │
│  │              ┌─────────────────┐                             │  │
│  │              │ vLLM Proxy/Spawn│                             │  │
│  │              │ (External vLLM) │                             │  │
│  │              └─────────────────┘                             │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │           Observability & Telemetry                          │  │
│  │                                                               │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │  │
│  │  │ GPU Monitor     │  │ Prometheus      │  │ Metrics      │ │  │
│  │  │ (AsyncGPUMonitor)│ │ Exporter        │  │ History      │ │  │
│  │  │                 │  │                 │  │ Buffer       │ │  │
│  │  │ • Memory usage  │  │ • Batch size    │  │              │ │  │
│  │  │ • Utilization   │  │ • Latency dist  │  │ • Time-series│ │  │
│  │  │ • Peak tracking │  │ • Throughput    │  │ • Windowing  │ │  │
│  │  │                 │  │ • Queue length  │  │              │ │  │
│  │  └─────────────────┘  └─────────────────┘  └──────────────┘ │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    GPU / Model                                │  │
│  │            ┌──────────────────────────┐                       │  │
│  │            │  HuggingFace Transformer │                       │  │
│  │            │  (Causal LM)             │                       │  │
│  │            └──────────────────────────┘                       │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘


KEY ARCHITECTURAL BOUNDARIES:

✅ CLIENT-SIDE (llm-benchmark-client):
   • Workload generation & orchestration (workload.py)
   • Request arrival pattern simulation (arrival_patterns.py)
   • Black-box latency measurement (VLLMClient with streaming)
   • Result collection & analysis (RequestRecord, metrics, plots)
   • Visualization & reporting (analysis module)
   • Metrics scraping via HTTP (MetricsPoller, GPUPeakWatcher)

❌ CLIENT SHOULD NOT:
   • Simulate server-side batching (REMOVED naive_batch_scheduler)
   • Directly access server GPU via pynvml (use /metrics instead)
   • Dictate server scheduling policies

✅ SERVER-SIDE (llm-scheduler-server):
   • OpenAI-compatible API endpoints (FastAPI with multiple modes)
   • Request batching & scheduling (BatchingServer, NaiveScheduler)
   • Model inference execution (BatchProcessor, VLLMServer)
   • KV cache management (via vLLM integration)
   • Resource monitoring (AsyncGPUMonitor)
   • Prometheus metrics exposure (multiple endpoints)

❌ SERVER SHOULD NOT:
   • Generate benchmark reports/plots
   • Implement workload generators
   • Couple to specific client patterns


COMMUNICATION CONTRACT:

Client → Server:
  POST /v1/completions {"prompt": "...", "max_tokens": 128, "stream": true}

Server → Client (streaming):
  data: {"choices": [{"text": "token", "finish_reason": null}]}
  data: {"choices": [{"text": " next", "finish_reason": null}]}
  data: [DONE]

Client → Server (telemetry):
  GET /metrics  (Prometheus format)
  GET /metrics/json  (Structured JSON format)
  GET /metrics/csv  (CSV export format)
  GET /metrics/history?window=60  (Time-series data)
  GET /metrics/summary  (Aggregated statistics)
  GET /metrics/throughput-latency  (Performance curves)


INDUSTRY ALIGNMENT:
  vLLM Pattern:    Client (arbitrary) → HTTP API → vLLM (continuous batching)
  OpenAI Pattern:  Client (apps/tools) → REST API → Proprietary serving
  TGI Pattern:     Client (HTTP/gRPC) → API → HF TGI (dynamic batching)
```

---

## Summary of Misplaced Responsibilities

### ✅ Current Implementation Status

1. **Client Architecture (llm-benchmark-client)**
   - **Workload Generation**: `workload.py` with multiple data sources (demo, wikitext, lambada, file-based)
   - **Arrival Patterns**: `arrival_patterns.py` with Poisson and closed-loop patterns
   - **HTTP Client**: `VLLMClient` with streaming support for TTFT measurement
   - **Telemetry**: `MetricsPoller` for server metrics, `GPUPeakWatcher` for local GPU monitoring
   - **Analysis**: Complete analysis pipeline with plots, reports, and metrics computation

2. **Server Architecture (llm-scheduler-server)**
   - **Multi-Mode Support**: BatchingServer (custom), VLLMServer (embedded), vLLM Proxy/Spawn
   - **Scheduling**: NaiveScheduler with FCFS and timeout-based batching
   - **Model Management**: ModelManager with HuggingFace integration
   - **Batch Processing**: BatchProcessor for custom inference pipeline
   - **Observability**: AsyncGPUMonitor, comprehensive Prometheus metrics, metrics history

### ✅ Correctly Separated

- **Client**: Workload generation, request patterns, latency measurement, analysis, visualization
- **Server**: Request handling, batching, inference execution, resource monitoring
- **Communication**: Clean HTTP API contract with multiple metrics endpoints

---

## Current Architecture Status

The architecture has been successfully implemented with proper client-server separation:

1. **✅ Client-Side (llm-benchmark-client)**: Complete benchmark harness with workload generation, arrival patterns, HTTP client, telemetry collection, and comprehensive analysis pipeline

2. **✅ Server-Side (llm-scheduler-server)**: Multi-mode inference server supporting custom batching, embedded vLLM, and proxy/spawn modes with full observability

3. **✅ Clean Separation**: No client-side batching simulation, proper HTTP-based telemetry, standardized OpenAI-compatible API

4. **✅ Rich Metrics**: Multiple metrics endpoints (Prometheus, JSON, CSV, history, summary, throughput-latency curves)

5. **✅ Production Ready**: Comprehensive monitoring, error handling, and configurable deployment options

