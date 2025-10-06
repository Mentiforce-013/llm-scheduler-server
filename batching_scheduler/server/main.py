from fastapi import FastAPI, Request as FastAPIRequest, HTTPException
from fastapi.responses import Response, JSONResponse
from http import HTTPStatus
import uvicorn
import logging
import time
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# This should be one of the first imports to ensure logging is configured.
from batching_scheduler.utils.logging import setup_logging
from batching_scheduler.utils.config import config, parse_args
from batching_scheduler.utils import metrics
from batching_scheduler.utils.metrics_exporter import (
    export_metrics_json,
    export_metrics_csv,
    get_summary_stats
)

# Parse CLI args and update config
config = parse_args()

# Setup logging
setup_logging(config)
logger = logging.getLogger(__name__)


from batching_scheduler.server.server import BatchingServer


app = FastAPI(
    title="Batching Scheduler Server",
    version="0.1.0",
    description="A vLLM-compatible server for batching ML inference requests.",
)

# Global server instance
server = BatchingServer(config)


@app.on_event("startup")
async def startup_event():
    """
    Event handler for server startup.
    Initializes the model manager, scheduler, and other components.
    """
    await server.startup()
    logger.info("Server startup complete.")


@app.on_event("shutdown")
async def shutdown_event():
    """
    Event handler for server shutdown.
    Cleans up resources and ensures graceful termination.
    """
    await server.shutdown()
    logger.info("Server shutdown complete.")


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
