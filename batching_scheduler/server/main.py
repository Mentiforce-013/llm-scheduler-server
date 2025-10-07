from fastapi import FastAPI, Request as FastAPIRequest, HTTPException
from fastapi.responses import Response, JSONResponse
from http import HTTPStatus
import uvicorn
import logging
import time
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


from batching_scheduler.server.server import BatchingServer


# Global server instance
server = BatchingServer(config)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.
    Handles startup and shutdown events.
    """
    # Startup: Initializes the model manager, scheduler, and other components
    await server.startup()
    logger.info("Server startup complete.")

    yield

    # Shutdown: Cleans up resources and ensures graceful termination
    await server.shutdown()
    logger.info("Server shutdown complete.")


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
    Checks if the server is running and the model is loaded.
    """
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
    Mirrors the OpenAI API endpoint.
    """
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
    The main endpoint for handling inference requests.
    Accepts OpenAI-compatible completion requests.
    """
    start_time = time.time()
    metrics.REQUESTS_IN_FLIGHT.inc()

    try:
        request_data = await fastapi_request.json()

        # Create a request object and add it to the scheduler
        request = await server.add_request(request_data)
        logger.info(f"Received request {request.request_id}")

        # Wait for the request to be processed
        await request.wait_for_completion()

        # Return the result or raise an error
        if request.error:
            logger.error(f"Request {request.request_id} failed: {request.error}")
            metrics.REQUESTS_TOTAL.labels(status='error').inc()
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                detail=str(request.error)
            )

        logger.info(f"Request {request.request_id} completed successfully.")
        metrics.REQUESTS_TOTAL.labels(status='success').inc()
        return request.result
    finally:
        metrics.REQUESTS_IN_FLIGHT.dec()
        latency = time.time() - start_time
        metrics.REQUEST_LATENCY.observe(latency)


def start_server():
    """Utility function to start the Uvicorn server."""
    uvicorn.run(
        "batching_scheduler.server.main:app",
        host=config.host,
        port=config.port,
        # Use a single worker to avoid issues with shared state in this simple version
        workers=1,
        log_level=config.log_level.lower(),
        log_config=None, # We are using our own logging config
    )
