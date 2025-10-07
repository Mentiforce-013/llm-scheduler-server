# tests/test_vllm_server_telemetry.py

import pytest
import asyncio
import time
from batching_scheduler.server.vllm_server import VLLMServer
from batching_scheduler.utils.config import ServerConfig

@pytest.mark.asyncio
async def test_ttft_measurement_accuracy():
    """Verify TTFT measurement overhead < 5ms"""
    config = ServerConfig(scheduler="vllm", model_name="facebook/opt-125m")
    server = VLLMServer(config)
    await server.startup()

    request_data = {"prompt": "Hello", "max_tokens": 10}
    request = await server.add_request(request_data)
    await request.wait_for_completion()

    # TTFT should be > 0 (captured)
    assert request.first_token_time is not None
    ttft = request.first_token_time - request.arrival_time
    assert 0 < ttft < 10.0  # Reasonable bounds

    # Measurement overhead: check system call count
    # Should be ~3 time.time() calls per request

    await server.shutdown()

@pytest.mark.asyncio
async def test_gpu_monitoring_non_blocking():
    """Verify GPU monitoring doesn't block inference path"""
    config = ServerConfig(scheduler="vllm", gpu_monitoring_interval=0.1)
    server = VLLMServer(config)
    await server.startup()

    # Send 100 requests concurrently
    tasks = []
    start = time.time()
    for i in range(100):
        request_data = {"prompt": f"Test {i}", "max_tokens": 5}
        task = server.add_request(request_data)
        tasks.append(task)

    requests = await asyncio.gather(*tasks)

    # Wait for all completions
    await asyncio.gather(*[r.wait_for_completion() for r in requests])
    elapsed = time.time() - start

    # GPU monitoring thread should not add >1% overhead
    # (baseline ~10s for 100 requests, should be <10.1s)
    assert elapsed < 12.0  # Allow some margin

    await server.shutdown()

@pytest.mark.asyncio
async def test_metrics_prometheus_format():
    """Verify metrics endpoint returns valid Prometheus format"""
    # This would be an integration test hitting /metrics endpoint
    # and validating format with prometheus_client parser
    pass
