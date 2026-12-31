import asyncio
import json
import unittest

import httpx
from batching_scheduler.utils import metrics
from batching_scheduler.server.request import Request
from unittest.mock import patch, MagicMock
from contextlib import ExitStack

from fastapi.testclient import TestClient

# Mock the config before importing the app
with patch('batching_scheduler.utils.config.parse_args') as mock_parse_args:
    from batching_scheduler.utils.config import ServerConfig
    mock_parse_args.return_value = ServerConfig(
        scheduler="naive",
        model_name="mock/mock-model",
        max_batch_size=4,
        batch_timeout=0.1,
        device="cpu"
    )
    from batching_scheduler.server import main
    app = main.app


class TestServerIntegration(unittest.TestCase):
    """Integration tests for the FastAPI server."""

    def setUp(self):
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        for factory in ("AutoTokenizer", "AutoModelForCausalLM"):
            self.resources.enter_context(patch(
                f"batching_scheduler.engine.model_manager.{factory}.from_pretrained",
                return_value=MagicMock(device="cpu"),
            ))
        self.client = self.resources.enter_context(TestClient(app))

    def test_health_check(self):
        """Test the /health endpoint."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])
        self.assertEqual(response.json()["scheduler"], "naive")
        self.assertEqual(response.json()["runtime"], "custom")

    def test_greedy_and_special_token_controls(self):
        for invalid in ({"temperature": 0.8}, {"temperature": False}, {"add_special_tokens": "false"}):
            reply = self.client.post("/v1/completions", json={"prompt": "x", **invalid})
            self.assertEqual(reply.status_code, 400)

    def test_tokenize_preflight_uses_the_serving_tokenizer(self):
        tokenizer = main.server.model_manager.get_tokenizer()
        tokenizer.encode.return_value = [1, 8, 3]
        body = {"prompt": "rendered", "add_special_tokens": False}
        result = self.client.post("/v1/tokenize", json=body)
        self.assertEqual(result.json()["tokens"], [1, 8, 3])
        tokenizer.encode.assert_called_once_with("rendered", add_special_tokens=False)

    def test_models_endpoint(self):
        """Test the /v1/models endpoint."""
        response = self.client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"][0]["id"], "mock/mock-model")

    def test_metrics_history_endpoint(self):
        """Test the /metrics/history endpoint."""
        # Test without window parameter (all history)
        response = self.client.get("/metrics/history")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Verify response structure
        self.assertIn("data_points", data)
        self.assertIn("count", data)
        self.assertIn("window_seconds", data)
        self.assertIn("oldest_timestamp", data)
        self.assertIn("newest_timestamp", data)
        self.assertIn("buffer_size", data)
        self.assertIn("buffer_max_size", data)

        # Verify it's a list
        self.assertIsInstance(data["data_points"], list)

        # Test with window parameter
        response = self.client.get("/metrics/history?window=60")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["window_seconds"], 60)

    def test_metrics_endpoint(self):
        """Test that the /metrics endpoint returns Prometheus metrics."""
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)

        # Check for some key metrics in the output
        metrics_text = response.content.decode('utf-8')
        self.assertIn("batching_scheduler_requests_total", metrics_text)
        self.assertIn("batching_scheduler_batch_size", metrics_text)
        self.assertIn("batching_scheduler_time_to_first_token_seconds", metrics_text)
        self.assertIn("batching_scheduler_time_per_output_token_seconds", metrics_text)
        self.assertIn("batching_scheduler_tokens_total", metrics_text)

    def test_metrics_json_endpoint(self):
        """Test that the /metrics/json endpoint returns JSON formatted metrics."""
        response = self.client.get("/metrics/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/json")

        data = response.json()
        self.assertIn("metrics", data)
        self.assertIn("total_metrics", data)
        self.assertIsInstance(data["metrics"], dict)
        self.assertGreater(data["total_metrics"], 0)

    def test_metrics_csv_endpoint(self):
        """Test that the /metrics/csv endpoint returns CSV formatted metrics."""
        response = self.client.get("/metrics/csv")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/csv; charset=utf-8")

        csv_text = response.content.decode('utf-8')
        # Check CSV has header
        self.assertIn("metric_name", csv_text)
        self.assertIn("metric_type", csv_text)
        self.assertIn("value", csv_text)
        # Check has data
        lines = csv_text.strip().split('\n')
        self.assertGreater(len(lines), 1)  # Header + at least one data row

    def test_metrics_summary_endpoint(self):
        """Test that the /metrics/summary endpoint returns aggregated stats."""
        response = self.client.get("/metrics/summary")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        # Check structure
        self.assertIn("requests", data)
        self.assertIn("batching", data)
        self.assertIn("tokens", data)
        self.assertIn("gpu", data)

    def test_metrics_throughput_latency_endpoint(self):
        """Test the /metrics/throughput-latency endpoint for performance curves."""
        response = self.client.get("/metrics/throughput-latency")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        # Check main sections
        self.assertIn("throughput", data)
        self.assertIn("latency", data)
        self.assertIn("percentiles", data)
        self.assertIn("metadata", data)

        # Check throughput data
        self.assertIn("tokens_per_second_output", data["throughput"])
        self.assertIn("requests_in_flight", data["throughput"])

        # Check latency has all metrics
        self.assertIn("request", data["latency"])
        self.assertIn("ttft", data["latency"])
        self.assertIn("tpot", data["latency"])

        # Check percentiles structure (if data exists)
        if data["percentiles"]:
            for metric in data["percentiles"].values():
                if metric:  # Only check if percentiles were calculated
                    self.assertIn("p50", metric)
                    self.assertIn("p95", metric)
                    self.assertIn("p99", metric)


class SplitStream(httpx.AsyncByteStream):
    first = b'data: {"choices":[{"text":"hello"}]}\n\n'
    last = b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'

    def __init__(self):
        self.received = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        yield self.first
        # The upstream will only finish if the proxy delivers its first chunk
        # to the downstream before buffering the whole response.
        await asyncio.wait_for(self.received.wait(), timeout=2)
        yield self.last

    async def aclose(self):
        self.closed = True


async def asgi_completion(on_body, *, disconnect=False):
    """Drive the real route and observe ASGI chunks before HTTPX can buffer."""
    path = "/v1/completions"
    scope = {
        "type": "http", "http_version": "1.1", "scheme": "http",
        "method": "POST", "path": path, "headers": [],
        "query_string": b"", "asgi": {"version": "3.0", "spec_version": "2.3"},
    }
    body = json.dumps({"prompt": "test", "stream": True, "max_tokens": 3}).encode()
    disconnected = asyncio.Event()

    async def receive():
        nonlocal body
        if body:
            content, body = body, None
            return {"type": "http.request", "body": content}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message["body"]:
            on_body(message["body"])
            if disconnect:
                disconnected.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=4)


class TestStreamingLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.initial = metrics.REQUESTS_IN_FLIGHT._value.get()
        self.success = metrics.REQUESTS_TOTAL.labels(status="success")._value
        self.error = metrics.REQUESTS_TOTAL.labels(status="error")._value

    async def test_proxy_relays_tokenization_and_greedy_controls(self):
        seen = []

        def respond(request):
            seen.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200, json={"tokens": [5]})

        body = {"prompt": "rendered", "add_special_tokens": False}
        async with httpx.AsyncClient(base_url="http://child", transport=httpx.MockTransport(respond)) as child:
            with patch.object(main.config, "runtime", "vllm"), patch.object(
                app.state, "vllm_http", child, create=True
            ):
                async with httpx.AsyncClient(base_url="http://gateway", transport=httpx.ASGITransport(app=app)) as client:
                    self.assertEqual((await client.post("/v1/tokenize", json=body)).json()["tokens"], [5])
                    await client.post("/v1/completions", json={**body, "temperature": 0})
        self.assertEqual(seen, [("/tokenize", body), ("/v1/completions", {**body, "temperature": 0})])

    async def test_proxy_delivers_first_chunk_before_usage_and_closes(self):
        upstream = SplitStream()
        received = []
        before = self.success.get()

        def respond(request):
            self.assertEqual(request.url.path, "/v1/completions")
            self.assertTrue(json.loads(request.content)["stream"])
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=upstream)

        def on_body(chunk):
            self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), self.initial + 1)
            self.assertFalse(upstream.closed)
            received.append(chunk)
            upstream.received.set()

        async with httpx.AsyncClient(
            base_url="http://child", transport=httpx.MockTransport(respond)
        ) as client:
            with patch.object(main.config, "runtime", "vllm"), patch.object(
                app.state, "vllm_http", client, create=True
            ):
                await asgi_completion(on_body)
        self.assertEqual(received, [upstream.first, upstream.last])
        self.assertTrue(upstream.closed)
        self.assertEqual(self.success.get(), before + 1)
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), self.initial)

    async def test_proxy_disconnect_releases_upstream(self):
        upstream = SplitStream()
        before = self.error.get()
        transport = httpx.MockTransport(lambda req: httpx.Response(200, stream=upstream))
        async with httpx.AsyncClient(base_url="http://child", transport=transport) as client:
            with patch.object(main.config, "runtime", "vllm"), patch.object(
                app.state, "vllm_http", client, create=True
            ):
                await asgi_completion(lambda chunk: None, disconnect=True)
        self.assertTrue(upstream.closed)
        self.assertEqual(self.error.get(), before + 1)
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), self.initial)

    async def test_proxy_keeps_http_error_status_and_body(self):
        before = self.error.get()
        transport = httpx.MockTransport(lambda req: httpx.Response(429, json={"error": "busy"}))
        async with httpx.AsyncClient(base_url="http://child", transport=transport) as client:
            with patch.object(main.config, "runtime", "vllm"), patch.object(
                app.state, "vllm_http", client, create=True
            ):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://local"
                ) as downstream:
                    response = await downstream.post("/v1/completions", json={"stream": True})
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json(), {"error": "busy"})
        self.assertEqual(self.error.get(), before + 1)

    async def test_custom_stream_disconnect_cancels_request(self):
        request = Request({"stream": True})
        request.emit_delta("first")
        before = self.error.get()
        with patch.object(main.server, "add_request", return_value=request):
            await asgi_completion(lambda chunk: None, disconnect=True)
        self.assertTrue(request.cancelled)
        self.assertEqual(self.error.get(), before + 1)
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), self.initial)

    async def test_custom_stream_terminal_reason_and_usage(self):
        request = Request({"stream": True})
        request.emit_delta("word")
        request.emit_final({"completion_tokens": 1}, "length")
        request.emit_done()
        chunks = []
        with patch.object(main.server, "add_request", return_value=request):
            await asgi_completion(chunks.append)
        final = json.loads(chunks[-2].removeprefix(b"data: "))
        self.assertEqual(final["choices"][0]["finish_reason"], "length")
        self.assertEqual(final["usage"]["completion_tokens"], 1)
        self.assertEqual(chunks[-1], b"data: [DONE]\n\n")
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), self.initial)


if __name__ == "__main__":
    unittest.main()
