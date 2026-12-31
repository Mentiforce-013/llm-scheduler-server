import httpx
from fastapi import FastAPI, Request as FastAPIRequest, HTTPException
from fastapi.responses import Response, JSONResponse, StreamingResponse
from http import HTTPStatus
import uvicorn
import logging
import json
from contextlib import asynccontextmanager
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# This should be one of the first imports to ensure logging is configured.
from batching_scheduler.utils.logging import setup_logging
from batching_scheduler.utils.config import parse_args
from batching_scheduler.server.lifecycle import CompletionMetrics
from batching_scheduler.server.vllm_proxy import create_vllm_proxy_router, forward
from batching_scheduler.utils.metrics_exporter import (
    export_metrics_json,
    export_metrics_csv,
    get_summary_stats,
    get_throughput_latency_data
)

# Parse CLI args and update config
config = parse_args()

# Setup logging
setup_logging(config)
logger = logging.getLogger(__name__)
for warning in config.startup_warnings:
    logger.warning(warning)

# Be quiet in vLLM runtime: avoid noisy module-level prints
if config.runtime != "vllm":
    print(f"[main] Module loaded, config parsed", flush=True)
    print(f"[main]   Runtime: {config.runtime}", flush=True)
    print(f"[main]   Scheduler: {config.scheduler}", flush=True)
    print(f"[main]   Model: {config.model_name}", flush=True)
    print(f"[main]   Device: {config.device}", flush=True)
else:
    print(f"[main] Module loaded, runtime=vllm", flush=True)

from batching_scheduler.server.server import BatchingServer

# Runtime-based server composition
if config.runtime == "vllm":
    # Spawned vLLM subprocess + proxy; no local model engine.
    server = None  # type: ignore
    logger.info(f"Using spawned vLLM runtime with base URL {config.vllm_base_url}")
else:
    server = BatchingServer(config)
    logger.info(f"Using BatchingServer with {config.scheduler} scheduler")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if config.runtime == "vllm":
        from batching_scheduler.server.vllm_spawn import VLLMSubprocessManager

        child = VLLMSubprocessManager(
            host=config.vllm_host,
            port=config.vllm_port,
            model_name=config.model_name,
            extra_args=config.vllm_launch_args,
        )
        app.state.vllm_child = child
        await child.start()
        try:
            # Pool connections across requests, but keep streaming reads open
            # as long as generation needs. Health probes have a shorter limit.
            async with httpx.AsyncClient(
                base_url=config.vllm_base_url, timeout=httpx.Timeout(10.0, read=None),
            ) as app.state.vllm_http:
                yield
        finally:
            await child.stop()
    else:
        await server.startup()
        try:
            yield
        finally:
            await server.shutdown()


app = FastAPI(
    title="Batching Scheduler Server",
    version="0.1.0",
    description="A vLLM-compatible server for batching ML inference requests.",
    lifespan=lifespan,
)
app.add_middleware(CompletionMetrics)


@app.get("/health", status_code=HTTPStatus.OK)
async def health_check():
    """
    Health check endpoint.
    In vLLM runtime, checks child vLLM health via /v1/models.
    """
    identity = {
        "runtime": config.runtime,
        "scheduler": config.scheduler if config.runtime == "custom" else None,
    }
    if config.runtime == "vllm":
        try:
            resp = await app.state.vllm_http.get("/v1/models", timeout=5.0)
            return {**identity, "status": "ok" if resp.status_code == 200 else "degraded",
                    "vllm_status": resp.status_code}
        except httpx.RequestError:
            return JSONResponse(status_code=503, content={**identity, "status": "unavailable"})
    return {**identity, "status": "ok", "model_loaded": server.model_manager.get_model() is not None}


@app.get("/metrics", status_code=HTTPStatus.OK)
def get_metrics():
    """Prometheus metrics endpoint (text format)."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/metrics/json", status_code=HTTPStatus.OK)
def get_metrics_json():
    """
    Export metrics in JSON format.

    Returns all Prometheus metrics as structured JSON, grouped by metric name.
    Useful for programmatic access and custom dashboards.
    """
    return JSONResponse(content=export_metrics_json())


@app.get("/metrics/csv", status_code=HTTPStatus.OK)
def get_metrics_csv():
    """
    Export metrics in CSV format.

    Returns all Prometheus metrics as CSV with headers:
    metric_name, metric_type, value, labels, timestamp, documentation
    """
    csv_data = export_metrics_csv()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=metrics.csv"}
    )


@app.get("/metrics/summary", status_code=HTTPStatus.OK)
def get_metrics_summary():
    """
    Get a summary of key metrics.

    Returns aggregated statistics for:
    - Requests (in flight, total by status)
    - Batching (queue length)
    - Tokens (total counts, throughput)
    - GPU memory (allocated, reserved, peak)

    Ideal for simple monitoring dashboards.
    """
    return JSONResponse(content=get_summary_stats())


@app.get("/metrics/throughput-latency", status_code=HTTPStatus.OK)
def get_throughput_latency():
    """
    Get throughput and latency data for performance curve plotting.

    Returns correlated data points including:
    - Throughput: tokens/sec (input/output), requests in flight
    - Latency: average and percentiles (p50, p95, p99) for:
      * End-to-end request latency
      * TTFT (Time to First Token)
      * TPOT (Time Per Output Token)
      * Batch processing latency
    - Metadata: queue length, batch sizes

    Perfect for generating throughput-latency performance curves
    and analyzing system behavior under different loads.

    Example use case:
      Collect this endpoint periodically under varying load
      to plot latency (y-axis) vs throughput (x-axis) curves.
    """
    return JSONResponse(content=get_throughput_latency_data())


@app.get("/metrics/history", status_code=HTTPStatus.OK)
def get_metrics_history(window: int = None):
    """
    Get time-series metrics history for analysis and visualization.

    This endpoint provides historical data points collected via
    event-driven mechanism (triggered on batch completion) with
    timeout fallback (captures idle periods).

    Query Parameters:
        window: Optional time window in seconds (e.g., ?window=60 for last minute).
                If omitted, returns all available history.

    Returns:
        JSON object containing:
        - data_points: Array of timestamped metrics snapshots
        - count: Number of data points returned
        - window_seconds: Requested time window (or null for all)
        - oldest_timestamp: Unix epoch of oldest point (or null if empty)
        - newest_timestamp: Unix epoch of newest point (or null if empty)

    Each data point includes:
        - timestamp: Unix epoch time (float)
        - throughput: {tokens_per_second_input, tokens_per_second_output, requests_in_flight}
        - latency: {request, ttft, tpot, batch_processing} with count, sum, average
        - percentiles: {request_latency, ttft, tpot, batch_processing} with p50, p95, p99
        - metadata: {queue_length, batch_size_avg}
        - collection_trigger: "batch_completion" or "timeout" (event vs polling)

    Examples:
        # Get last 5 minutes of history
        GET /metrics/history?window=300

        # Get all available history
        GET /metrics/history

        # Plot throughput over time
        import requests, matplotlib.pyplot as plt
        resp = requests.get("http://localhost:8000/metrics/history?window=600")
        data = resp.json()["data_points"]
        times = [p["timestamp"] for p in data]
        throughput = [p["throughput"]["tokens_per_second_output"] for p in data]
        plt.plot(times, throughput)
        plt.xlabel("Time"); plt.ylabel("Tokens/sec"); plt.show()

    Notes:
        - Collection is event-driven: immediate capture after batch processing
        - Timeout fallback ensures idle periods (zero throughput) are recorded
        - Buffer is circular: oldest data evicted when full (default: 1000 points)
        - Disable via config: metrics_history_enabled=false
    """
    if config.runtime == "vllm":
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED,
            detail="Metrics history is unavailable in vLLM runtime."
        )

    if not server.metrics_history:
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED,
            detail="Metrics history is disabled. Enable with metrics_history_enabled=true in config."
        )

    history = server.metrics_history.get_history(window_seconds=window)

    return JSONResponse(content={
        "data_points": history,
        "count": len(history),
        "window_seconds": window,
        "oldest_timestamp": history[0]["timestamp"] if history else None,
        "newest_timestamp": history[-1]["timestamp"] if history else None,
        "buffer_size": server.metrics_history.size(),
        "buffer_max_size": server.config.metrics_history_size
    })


@app.get("/v1/models", status_code=HTTPStatus.OK)
async def show_models():
    """
    Lists the available models.
    In vLLM runtime, forward to child; else return local model.
    """
    if config.runtime == "vllm":
        try:
            r = await app.state.vllm_http.get("/v1/models", timeout=10.0)
        except httpx.RequestError as exc:
            raise HTTPException(502, "vLLM is unavailable") from exc
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    else:
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model_name,
                    "object": "model",
                    "owned_by": "user",
                    "permission": [],
                }
            ],
        }


async def stream_sse(request):
    while True:
        event = await request.stream_queue.get()
        if event.kind == "done":
            yield "data: [DONE]\n\n"
            return
        if event.kind == "error":
            chunk = {"error": {"message": event.error or "streaming error", "type": "server_error"}}
        else:
            chunk = {
                "id": f"cmpl-{request.request_id}",
                "object": "text_completion",
                "created": event.created,
                "model": config.model_name,
                "choices": [{
                    "text": event.text,
                    "index": 0,
                    "finish_reason": event.finish_reason,
                }],
            }
            if event.kind == "final":
                chunk["usage"] = event.usage
        yield f"data: {json.dumps(chunk)}\n\n"


async def _prompt_payload(fastapi_request: FastAPIRequest):
    try:
        request_data = await fastapi_request.json()
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, "Invalid JSON request body") from exc
    if not isinstance(request_data, dict) or not isinstance(request_data.get("prompt"), str):
        raise HTTPException(400, "Provide a single text prompt")
    if type(request_data.get("add_special_tokens", True)) is not bool:
        raise HTTPException(400, "add_special_tokens must be boolean")
    return request_data


@app.post("/v1/tokenize")
async def tokenize(fastapi_request: FastAPIRequest):
    """Compare input IDs before a run, without enqueuing model work."""
    if config.runtime == "vllm":
        return await forward(fastapi_request, "tokenize")
    data = await _prompt_payload(fastapi_request)
    tokens = server.model_manager.get_tokenizer().encode(
        data["prompt"], add_special_tokens=data.get("add_special_tokens", True),
    )
    return {"tokens": tokens, "count": len(tokens), "max_model_len": 512}


@app.post("/v1/completions")
async def create_completion(fastapi_request: FastAPIRequest):
    if config.runtime == "vllm":
        return await forward(fastapi_request, "completions")

    request_data = await _prompt_payload(fastapi_request)
    temperature = request_data.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise HTTPException(400, "Custom decoding is greedy. Use temperature=0")
    limit = request_data.get("max_tokens", 50)
    if type(limit) is not int or limit <= 0:
        raise HTTPException(400, "max_tokens must be a positive integer")
    request = await server.add_request(request_data)
    fastapi_request.state.inference_request = request

    if request.stream:
        return StreamingResponse(stream_sse(request), media_type="text/event-stream")

    await request.wait_for_completion()
    if request.error:
        logger.error("Request %s failed: %s", request.request_id, request.error)
        raise HTTPException(500, "Model generation failed")
    return request.result


if config.runtime == "vllm":
    app.include_router(create_vllm_proxy_router())


def start_server():
    """Utility function to start the Uvicorn server."""
    quiet_spawn = (config.runtime == "vllm")
    if not quiet_spawn:
        logger.info(f"Starting server on {config.host}:{config.port}")
        logger.info(f"Runtime: {config.runtime}")
        if config.runtime == "custom":
            logger.info(f"Scheduler: {config.scheduler}")
        else:
            logger.info(f"vLLM target: {config.vllm_base_url}")
        print(f"\n{'='*60}", flush=True)
        print(f"Starting Batching Scheduler Server", flush=True)
        print(f"  Host: {config.host}:{config.port}", flush=True)
        print(f"  Runtime: {config.runtime}", flush=True)
        if config.runtime == "custom":
            print(f"  Scheduler: {config.scheduler}", flush=True)
        print(f"  Model: {config.model_name}", flush=True)
        if config.runtime == "vllm":
            print(f"  vLLM target: {config.vllm_base_url}", flush=True)
        print(f"{'='*60}\n", flush=True)

    uvicorn.run(
        "batching_scheduler.server.main:app",
        host=config.host,
        port=config.port,
        # Use a single worker to avoid issues with shared state in this simple version
        workers=1,
        log_level=("warning" if quiet_spawn else config.log_level.lower()),
        log_config=None, # We are using our own logging config
        access_log=(False if quiet_spawn else True),
    )


if __name__ == "__main__":
    start_server()
