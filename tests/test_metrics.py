import unittest
from unittest.mock import MagicMock, patch

from batching_scheduler.utils import metrics
from batching_scheduler.utils.metrics_exporter import _calculate_percentiles, get_throughput_latency_data
from batching_scheduler.utils.gpu_monitor import GPUMonitor


class TestMetricSemantics(unittest.TestCase):
    """Tests for semantic correctness of metrics."""

    def _get_histogram_count(self, histogram):
        """Get count value from histogram by parsing collect() output."""
        samples = list(histogram.collect())
        if samples:
            for sample in samples[0].samples:
                if '_count' in sample.name:
                    return sample.value
        return 0.0

    def _reset_request_metrics(self):
        """Reset request lifecycle metrics to known state."""
        # Reset Gauge to 0
        current_value = metrics.REQUESTS_IN_FLIGHT._value.get()
        if current_value > 0:
            metrics.REQUESTS_IN_FLIGHT.dec(current_value)
        elif current_value < 0:
            metrics.REQUESTS_IN_FLIGHT.inc(-current_value)
        
        # For Counter and Histogram, we'll track initial state
        # since they don't have direct reset methods
        self._initial_requests_total_success = metrics.REQUESTS_TOTAL.labels(status="success")._value.get()
        self._initial_requests_total_error = metrics.REQUESTS_TOTAL.labels(status="error")._value.get()
        self._initial_request_latency_count = self._get_histogram_count(metrics.REQUEST_LATENCY)
        self._initial_request_latency_sum = metrics.REQUEST_LATENCY._sum.get()

    def _reset_token_metrics(self):
        """Reset token metrics to known state."""
        self._initial_tokens_input = metrics.TOKENS_PROCESSED.labels(type="input")._value.get()
        self._initial_tokens_output = metrics.TOKENS_PROCESSED.labels(type="output")._value.get()
        # Reset throughput gauges to 0
        metrics.TOKEN_THROUGHPUT.labels(type="input").set(0)
        metrics.TOKEN_THROUGHPUT.labels(type="output").set(0)

    def _reset_timing_metrics(self):
        """Reset TTFT and TPOT histograms to known state."""
        self._initial_ttft_count = self._get_histogram_count(metrics.TTFT)
        self._initial_ttft_sum = metrics.TTFT._sum.get()
        self._initial_tpot_count = self._get_histogram_count(metrics.TPOT)
        self._initial_tpot_sum = metrics.TPOT._sum.get()

    def test_request_lifecycle_metrics_increment_and_decrement(self):
        """Request lifecycle leaves in-flight at zero and bumps success/latency once."""
        # Reset metrics to known state
        self._reset_request_metrics()
        
        # Simulate request lifecycle
        metrics.REQUESTS_IN_FLIGHT.inc()
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), 1)
        
        # Record latency and complete request
        latency = 0.2
        metrics.REQUEST_LATENCY.observe(latency)
        metrics.REQUESTS_IN_FLIGHT.dec()
        metrics.REQUESTS_TOTAL.labels(status="success").inc()
        
        # Assertions
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), 0)
        self.assertEqual(
            metrics.REQUESTS_TOTAL.labels(status="success")._value.get(),
            self._initial_requests_total_success + 1
        )
        self.assertEqual(
            self._get_histogram_count(metrics.REQUEST_LATENCY),
            self._initial_request_latency_count + 1
        )
        self.assertAlmostEqual(
            metrics.REQUEST_LATENCY._sum.get(),
            self._initial_request_latency_sum + latency,
            places=5
        )

    def test_request_metrics_record_error_status_and_cleanup(self):
        """Success/error counters diverge while in-flight gauge always returns to zero."""
        # Reset metrics to known state
        self._reset_request_metrics()
        
        # Simulate success request
        metrics.REQUESTS_IN_FLIGHT.inc()
        metrics.REQUESTS_IN_FLIGHT.dec()
        metrics.REQUESTS_TOTAL.labels(status="success").inc()
        
        # Simulate error request
        metrics.REQUESTS_IN_FLIGHT.inc()
        metrics.REQUESTS_IN_FLIGHT.dec()
        metrics.REQUESTS_TOTAL.labels(status="error").inc()
        
        # Assertions
        self.assertEqual(metrics.REQUESTS_IN_FLIGHT._value.get(), 0)
        self.assertEqual(
            metrics.REQUESTS_TOTAL.labels(status="success")._value.get(),
            self._initial_requests_total_success + 1
        )
        self.assertEqual(
            metrics.REQUESTS_TOTAL.labels(status="error")._value.get(),
            self._initial_requests_total_error + 1
        )

    def test_ttft_and_tpot_histograms_record_correct_values(self):
        """Histogram sums/counts reflect TTFT/TPOT computed from deterministic timeline."""
        # Reset timing metrics
        self._reset_timing_metrics()
        
        # Create fake request state
        arrival_time = 0.0
        first_token_time = 0.1
        completion_time = 0.3
        output_tokens = 20
        
        # Calculate metrics using production formula
        ttft = first_token_time - arrival_time
        tpot = (completion_time - first_token_time) / (output_tokens - 1)
        
        # Record metrics
        metrics.TTFT.observe(ttft)
        metrics.TPOT.observe(tpot)
        
        # Assertions
        self.assertEqual(
            self._get_histogram_count(metrics.TTFT),
            self._initial_ttft_count + 1
        )
        self.assertAlmostEqual(
            metrics.TTFT._sum.get(),
            self._initial_ttft_sum + ttft,
            places=5
        )
        self.assertEqual(
            self._get_histogram_count(metrics.TPOT),
            self._initial_tpot_count + 1
        )
        self.assertAlmostEqual(
            metrics.TPOT._sum.get(),
            self._initial_tpot_sum + tpot,
            places=5
        )

    def test_token_counters_and_throughput_gauge(self):
        """Token counters accumulate deltas and throughput gauge reflects rate calculation."""
        # Reset token metrics
        self._reset_token_metrics()
        
        # Simulate token stats
        input_tokens = 50
        output_tokens = 100
        duration_s = 2.0
        throughput = output_tokens / duration_s
        
        metrics.TOKENS_PROCESSED.labels(type="input").inc(input_tokens)
        metrics.TOKENS_PROCESSED.labels(type="output").inc(output_tokens)
        metrics.TOKEN_THROUGHPUT.labels(type="output").set(throughput)
        
        # Assertions
        self.assertEqual(
            metrics.TOKENS_PROCESSED.labels(type="input")._value.get(),
            self._initial_tokens_input + input_tokens
        )
        self.assertEqual(
            metrics.TOKENS_PROCESSED.labels(type="output")._value.get(),
            self._initial_tokens_output + output_tokens
        )
        self.assertAlmostEqual(
            metrics.TOKEN_THROUGHPUT.labels(type="output")._value.get(),
            throughput,
            places=5
        )


class TestMetricsRegistry(unittest.TestCase):
    """Tests for Prometheus metrics registration."""

    def test_request_metrics_exist(self):
        """Verify all request-level metrics are registered."""
        self.assertIsNotNone(metrics.REQUESTS_IN_FLIGHT)
        self.assertIsNotNone(metrics.REQUESTS_TOTAL)
        self.assertIsNotNone(metrics.REQUEST_LATENCY)

    def test_batch_metrics_exist(self):
        """Verify all batch-level metrics are registered."""
        self.assertIsNotNone(metrics.BATCH_SIZE)
        self.assertIsNotNone(metrics.BATCH_PROCESSING_LATENCY)

    def test_scheduler_metrics_exist(self):
        """Verify scheduler metrics are registered."""
        self.assertIsNotNone(metrics.SCHEDULER_QUEUE_LENGTH)
        self.assertIsNotNone(metrics.DYNAMIC_TARGET_BATCH_SIZE)
        self.assertIsNotNone(metrics.DYNAMIC_CURRENT_TIMEOUT_MS)
        self.assertIsNotNone(metrics.DYNAMIC_RELEASE_REASON)

    def test_token_metrics_exist(self):
        """Verify all token-level metrics are registered."""
        self.assertIsNotNone(metrics.TTFT)
        self.assertIsNotNone(metrics.TPOT)
        self.assertIsNotNone(metrics.TOKENS_PROCESSED)
        self.assertIsNotNone(metrics.TOKEN_THROUGHPUT)

    def test_gpu_metrics_exist(self):
        """Verify GPU memory metrics are registered."""
        self.assertIsNotNone(metrics.GPU_MEMORY_ALLOCATED)
        self.assertIsNotNone(metrics.GPU_MEMORY_RESERVED)
        self.assertIsNotNone(metrics.GPU_MEMORY_PEAK)


class TestGPUMonitor(unittest.TestCase):
    """Tests for GPU monitoring utilities."""

    def test_gpu_monitor_cpu_mode(self):
        """CPU-only mode should mark CUDA unavailable and return no stats."""
        with patch('torch.cuda.is_available', return_value=False):
            monitor = GPUMonitor(device="cuda")
            self.assertFalse(monitor.cuda_available)
            self.assertIsNone(monitor.get_memory_stats())

    def test_gpu_monitor_cuda_mode(self):
        """CUDA mode should surface torch memory stats for the selected device."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated', return_value=1000), \
             patch('torch.cuda.memory_reserved', return_value=2000), \
             patch('torch.cuda.max_memory_allocated', return_value=1500):
            
            monitor = GPUMonitor(device="cuda")
            self.assertTrue(monitor.cuda_available)
            
            stats = monitor.get_memory_stats()
            self.assertIsNotNone(stats)
            self.assertEqual(stats["allocated"], 1000)
            self.assertEqual(stats["reserved"], 2000)
            self.assertEqual(stats["peak"], 1500)

    def test_gpu_monitor_memory_summary(self):
        """Memory summary should mention CPU mode when CUDA is unavailable."""
        with patch('torch.cuda.is_available', return_value=False):
            monitor = GPUMonitor(device="cuda")
            summary = monitor.get_memory_summary()
            self.assertIn("CPU mode", summary)

    def test_gpu_monitor_reset_peak_stats(self):
        """reset_peak_stats should delegate to torch reset helper exactly once."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.reset_peak_memory_stats') as mock_reset:
            
            monitor = GPUMonitor(device="cuda")
            monitor.reset_peak_stats()
            mock_reset.assert_called_once()

    def test_gpu_monitor_device_parsing(self):
        """Device string parsing should forward correct device id to torch calls."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated') as mock_alloc, \
             patch('torch.cuda.memory_reserved') as mock_reserved, \
             patch('torch.cuda.max_memory_allocated') as mock_peak:
            
            mock_alloc.return_value = 100
            mock_reserved.return_value = 200
            mock_peak.return_value = 150
            
            monitor = GPUMonitor(device="cuda:1")
            stats = monitor.get_memory_stats()
            
            # Verify device ID 1 was passed
            mock_alloc.assert_called_with(1)
            mock_reserved.assert_called_with(1)
            mock_peak.assert_called_with(1)


class TestMetricsIntegration(unittest.TestCase):
    """Integration tests for metrics collection."""

    def test_overflow_bucket_has_no_fabricated_percentile(self):
        values = _calculate_percentiles({"1.0": 80, "+Inf": 100})
        self.assertAlmostEqual(values["p50"], 0.625)
        self.assertIsNone(values["p95"])
        self.assertIsNone(values["p99"])

    def test_release_and_tensor_averages_are_independent(self):
        samples = [
            {"name": f"batching_scheduler_{name}", "labels": {}, "value": value}
            for name, value in [
                ("batch_size_sum", 8), ("batch_size_count", 2),
                ("tensor_batch_size_sum", 8), ("tensor_batch_size_count", 4),
            ]
        ]
        with patch("batching_scheduler.utils.metrics_exporter.get_metric_samples", return_value=samples):
            data = get_throughput_latency_data()
        self.assertEqual(data["metadata"]["batch_size_avg"], 4)
        self.assertEqual(data["metadata"]["tensor_batch_size_avg"], 2)

    def test_ttft_metric_observation(self):
        """Observing TTFT histogram should succeed (metric registered and writable)."""
        # This should not raise an error
        metrics.TTFT.observe(0.1)

    def test_tpot_metric_observation(self):
        """Observing TPOT histogram should succeed (metric registered and writable)."""
        metrics.TPOT.observe(0.01)

    def test_token_counter_increment(self):
        """Token counters accept increments for both input and output token types."""
        metrics.TOKENS_PROCESSED.labels(type="input").inc(100)
        metrics.TOKENS_PROCESSED.labels(type="output").inc(50)

    def test_token_throughput_gauge(self):
        """Throughput gauge accepts direct set calls per token type."""
        metrics.TOKEN_THROUGHPUT.labels(type="input").set(1000.5)
        metrics.TOKEN_THROUGHPUT.labels(type="output").set(500.2)

    def test_gpu_memory_gauges(self):
        """Test GPU memory gauges can be set."""
        metrics.GPU_MEMORY_ALLOCATED.set(1024 * 1024 * 100)  # 100 MB
        metrics.GPU_MEMORY_RESERVED.set(1024 * 1024 * 200)   # 200 MB
        metrics.GPU_MEMORY_PEAK.set(1024 * 1024 * 150)       # 150 MB


if __name__ == "__main__":
    unittest.main()

