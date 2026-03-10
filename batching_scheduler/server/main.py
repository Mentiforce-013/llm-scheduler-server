import asyncio
from fastapi import FastAPI, Request as FastAPIRequest, HTTPException
from fastapi.responses import Response, JSONResponse, StreamingResponse
from http import HTTPStatus
import uvicorn
import logging
import time
import json
import queue
from contextlib import asynccontextmanager
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# This should be one of the first imports to ensure logging is configured.
from batching_scheduler.utils.logging import setup_logging
from batching_scheduler.utils.config import config, parse_args
from batching_scheduler.utils import metrics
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
    """
    Lifespan context manager for FastAPI application.
    Handles startup and shutdown events.
    """
    # Be quiet in vLLM runtime
    quiet_spawn = (config.runtime == "vllm")
    if not quiet_spawn:
        print(f"\n[main] ========== LIFESPAN STARTUP ==========", flush=True)
        logger.info("Starting lifespan context")

    # Startup: Initializes the model manager, scheduler, and other components
    # Startup: Depending on mode
    try:
        if config.runtime == "vllm":
            # Spawn child and mount proxy
            if not quiet_spawn:
                print("[main] Starting vLLM runtime...", flush=True)
                logger.info("Initializing spawned vLLM runtime")

            if not quiet_spawn:
                print(f"[main] Spawning vLLM child at {config.vllm_host}:{config.vllm_port}", flush=True)
                logger.info(f"Creating VLLMSubprocessManager for {config.model_name}")

            from batching_scheduler.server.vllm_spawn import VLLMSubprocessManager
            app.state.vllm_child = VLLMSubprocessManager(
                host=config.vllm_host,
                port=config.vllm_port,
                model_name=config.model_name,
                extra_args=config.vllm_launch_args,
            )

            if not quiet_spawn:
                print("[main] Starting vLLM subprocess...", flush=True)
                logger.info("Starting vLLM subprocess")
            await app.state.vllm_child.start()
            if not quiet_spawn:
                print(f"[main] vLLM child spawned, proxy will forward to {config.vllm_base_url}", flush=True)
                logger.info(f"vLLM subprocess started, proxy configured for {config.vllm_base_url}")
            if not quiet_spawn:
                logger.info("Spawned vLLM runtime startup complete.")
                print(f"[main] Server ready on port {config.port}, proxying to vLLM at {config.vllm_base_url}", flush=True)
                print(f"[main] ========== STARTUP COMPLETE ==========\n", flush=True)
        else:
            if not quiet_spawn:
                print(f"[main] Starting {config.scheduler} scheduler...", flush=True)
                logger.info(f"Starting {config.scheduler} scheduler")
            await server.startup()
            if not quiet_spawn:
                logger.info("Server startup complete.")
                print(f"[main] ========== STARTUP COMPLETE ==========\n", flush=True)
    except Exception as e:
        if not quiet_spawn:
            logger.error(f"Error during startup: {e}", exc_info=True)
            print(f"[main] ERROR during startup: {e}", flush=True)
        raise

    yield

    # Shutdown: Cleans up resources and ensures graceful termination
    if not quiet_spawn:
        print(f"\n[main] ========== LIFESPAN SHUTDOWN ==========", flush=True)
        logger.info("Starting shutdown")

    try:
        if config.runtime == "vllm":
            if getattr(app.state, "vllm_child", None) is not None:
                if not quiet_spawn:
                    print(f"[main] Stopping vLLM child process...", flush=True)
                    logger.info("Stopping vLLM child process")
                await app.state.vllm_child.stop()
                if not quiet_spawn:
                    print(f"[main] vLLM child stopped", flush=True)
            if not quiet_spawn:
                logger.info("Spawned vLLM runtime shutdown complete.")
        else:
            if not quiet_spawn:
                print(f"[main] Shutting down server...", flush=True)
            await server.shutdown()
            if not quiet_spawn:
                logger.info("Server shutdown complete.")
        if not quiet_spawn:
            print(f"[main] ========== SHUTDOWN COMPLETE ==========\n", flush=True)
    except Exception as e:
        if not quiet_spawn:
            logger.error(f"Error during shutdown: {e}", exc_info=True)
            print(f"[main] ERROR during shutdown: {e}", flush=True)


app = FastAPI(
    title="Batching Scheduler Server",
    version="0.1.0",
    description="A vLLM-compatible server for batching ML inference requests.",
    lifespan=lifespan,
)


@app.get("/health", status_code=HTTPStatus.OK)
async def health_check():
    """
    Health check endpoint.
    In vLLM runtime, checks child vLLM health via /v1/models.
    """
    if config.runtime == "vllm":
        import httpx
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{config.vllm_base_url}/v1/models")
            return {"status": "ok" if resp.status_code == 200 else "degraded", "vllm_status": resp.status_code}
        except Exception as e:
            return JSONResponse(status_code=HTTPStatus.SERVICE_UNAVAILABLE, content={"status": "unavailable", "error": str(e)})
    else:
        model_loaded = server.model_manager.get_model() is not None
        return {"status": "ok", "model_loaded": model_loaded}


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
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{config.vllm_base_url}/v1/models")
            return JSONResponse(status_code=r.status_code, content=r.json())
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


@app.post("/v1/completions")
async def create_completion(fastapi_request: FastAPIRequest):
    """
    OpenAI-compatible completions endpoint.
    In vLLM runtime, forward to child with streaming; else use local server.
    """
    if config.runtime == "vllm":
        import httpx
        start_time = time.time()
        metrics.REQUESTS_IN_FLIGHT.inc()
        try:
            body = await fastapi_request.body()
            headers = dict(fastapi_request.headers)
            headers.pop("host", None)
            async with httpx.AsyncClient(timeout=None) as client:
                req = client.build_request("POST", f"{config.vllm_base_url}/v1/completions", headers=headers, content=body)
                r = await client.send(req)
                metrics.REQUESTS_TOTAL.labels(status='success' if r.status_code == 200 else 'error').inc()
                return JSONResponse(status_code=r.status_code, content=r.json())
        finally:
            metrics.REQUESTS_IN_FLIGHT.dec()
            latency = time.time() - start_time
            metrics.REQUEST_LATENCY.observe(latency)
    else:
        start_time = time.time()
        metrics.REQUESTS_IN_FLIGHT.inc()
        try:
            request_data = await fastapi_request.json()
            request = await server.add_request(request_data)
            logger.info(f"Received request {request.request_id}")

            if request.stream:
                async def stream_sse():
                    stream_had_error = False
                    while True:
                        if await fastapi_request.is_disconnected():
                            request.cancelled = True
                            break
                        try:
                            ev = await asyncio.to_thread(request.stream_queue.get, True, 0.25)
                        except queue.Empty:
                            continue

                        if ev.kind == "delta":
                            chunk = {
                                "id": f"cmpl-{request.request_id}",
                                "object": "text_completion",
                                "created": ev.created,
                                "model": config.model_name,
                                "choices": [{
                                    "text": ev.text,
                                    "index": 0,
                                    "finish_reason": None,
                                }],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        elif ev.kind == "final":
                            chunk = {
                                "id": f"cmpl-{request.request_id}",
                                "object": "text_completion",
                                "created": ev.created,
                                "model": config.model_name,
                                "choices": [{
                                    "text": "",
                                    "index": 0,
                                    "finish_reason": "stop",
                                }],
                                "usage": ev.usage,
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        elif ev.kind == "error":
                            stream_had_error = True
                            err = {"error": {"message": ev.error or "streaming error", "type": "server_error"}}
                            yield f"data: {json.dumps(err)}\n\n"
                        elif ev.kind == "done":
                            yield "data: [DONE]\n\n"
                            break

                    if stream_had_error:
                        metrics.REQUESTS_TOTAL.labels(status='error').inc()
                    else:
                        metrics.REQUESTS_TOTAL.labels(status='success').inc()

                return StreamingResponse(stream_sse(), media_type="text/event-stream")

            await request.wait_for_completion()
            if request.error:
                logger.error(f"Request {request.request_id} failed: {request.error}")
                metrics.REQUESTS_TOTAL.labels(status='error').inc()
                raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR, detail=str(request.error))
            logger.info(f"Request {request.request_id} completed successfully.")
            metrics.REQUESTS_TOTAL.labels(status='success').inc()
            return request.result
        finally:
            metrics.REQUESTS_IN_FLIGHT.dec()
            latency = time.time() - start_time
            metrics.REQUEST_LATENCY.observe(latency)

# Mount proxy router for vLLM runtime
if config.runtime == "vllm":
    from batching_scheduler.server.vllm_proxy import create_vllm_proxy_router
    app.include_router(create_vllm_proxy_router(config.vllm_base_url))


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
