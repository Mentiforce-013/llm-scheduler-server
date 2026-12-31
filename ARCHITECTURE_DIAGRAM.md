# Request and measurement paths

The [benchmark client](https://github.com/Mentiforce-013/llm-benchmark-client) controls arrivals and records user-visible timings. One server runtime is active at a time.

```mermaid
flowchart LR
    C[Benchmark client] -->|POST /v1/completions| H[FastAPI]
    H -->|custom| Q[FCFS queue]
    Q --> S{Release policy}
    S -->|Fixed| B[Scheduler release]
    S -->|Queue-aware| B
    B --> G[Group by consecutive output limit]
    G --> M[Transformers generate]
    M --> D[Decode each tensor row]
    D --> R[JSON or SSE response]
    H -->|vllm| P[Streaming proxy]
    P --> V[vLLM child]
    V --> R
    R --> C
```

## Which measurements belong together?

| Question | Source | Useful cross-check |
|---|---|---|
| How long did the caller wait? | Client request records | Separate time waiting for a client slot from transport and inference. |
| How long did work sit in the queue? | [Scheduler release](batching_scheduler/server/server.py) | Inspect queue depth and the active policy’s release reason. |
| How much work reached the model? | [Tensor shape at generation](batching_scheduler/engine/batch_processor.py) | Compare input rows per call with requests per release. |
| When did the first token arrive? | [Model callback](batching_scheduler/engine/batch_streamer.py) and client stream reader | Text decoding can buffer tokens. Compare durations within each clock domain. |
| Did the response finish? | [HTTP lifecycle](batching_scheduler/server/lifecycle.py) | Check both the final response and the client’s error and output records. |

A release of four requests with output limits `[8, 8, 4, 8]` becomes three sequential generation calls with row counts `[2, 1, 1]`. Preserving order explains why two requests with the same limit can still run separately. The model cannot admit new work mid-call.

The vLLM path uses the child’s own scheduler. Its internal metrics must be scraped from the child process. See the [operations guide](docs/operations.md) for the endpoints and the [CPU checks](README.md#check-batching-on-cpu) for the static batching test.
