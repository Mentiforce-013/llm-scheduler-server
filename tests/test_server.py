import unittest
from unittest.mock import patch, MagicMock
import os
import sys

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
import torch

# Mock the Hugging Face classes BEFORE importing anything
mock_tokenizer = MagicMock()
mock_tokenizer.return_value = {
    "input_ids": torch.randint(0, 100, (1, 5)),
    "attention_mask": torch.ones((1, 5)),
}
mock_tokenizer.pad_token = "[PAD]"
mock_tokenizer.pad_token_id = 0
mock_tokenizer.batch_decode.return_value = ["mock promptmock response"]

mock_model = MagicMock()
mock_model.device = "cpu"
mock_model.generate.return_value = torch.randint(0, 100, (1, 10))

# Patch transformers at the module level before any imports
mock_transformers = MagicMock()
mock_transformers.AutoTokenizer.from_pretrained.return_value = mock_tokenizer
mock_transformers.AutoModelForCausalLM.from_pretrained.return_value = mock_model

hf_patcher = patch.dict('sys.modules', {'transformers': mock_transformers})
hf_patcher.start()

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
    from batching_scheduler.server.main import app


class TestServerIntegration(unittest.TestCase):
    """Integration tests for the FastAPI server."""

    def setUp(self):
        # Create TestClient that will trigger startup/shutdown events
        self.client = TestClient(app)
        # Enter the client context to trigger startup
        self.client.__enter__()

    def test_health_check(self):
        """Test the /health endpoint."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])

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

    def tearDown(self):
        # Exit the client context to trigger shutdown
        self.client.__exit__(None, None, None)
        # Stop the patcher after tests are done
        hf_patcher.stop()


if __name__ == "__main__":
    unittest.main()
