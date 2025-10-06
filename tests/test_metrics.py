import unittest
from unittest.mock import MagicMock, patch
import torch

from batching_scheduler.utils import metrics
from batching_scheduler.utils.gpu_monitor import GPUMonitor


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
        """Test GPU monitor gracefully handles CPU-only mode."""
        with patch('torch.cuda.is_available', return_value=False):
            monitor = GPUMonitor(device="cuda")
            self.assertFalse(monitor.cuda_available)
            self.assertIsNone(monitor.get_memory_stats())

    def test_gpu_monitor_cuda_mode(self):
        """Test GPU monitor in CUDA mode."""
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
        """Test GPU memory summary formatting."""
        with patch('torch.cuda.is_available', return_value=False):
            monitor = GPUMonitor(device="cuda")
            summary = monitor.get_memory_summary()
            self.assertIn("CPU mode", summary)

    def test_gpu_monitor_reset_peak_stats(self):
        """Test resetting peak memory statistics."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.reset_peak_memory_stats') as mock_reset:
            
            monitor = GPUMonitor(device="cuda")
            monitor.reset_peak_stats()
            mock_reset.assert_called_once()

    def test_gpu_monitor_device_parsing(self):
        """Test GPU monitor parses device ID correctly."""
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

    def test_ttft_metric_observation(self):
        """Test TTFT metric can be observed."""
        # This should not raise an error
        metrics.TTFT.observe(0.1)

    def test_tpot_metric_observation(self):
        """Test TPOT metric can be observed."""
        metrics.TPOT.observe(0.01)

    def test_token_counter_increment(self):
        """Test token counters can be incremented."""
        metrics.TOKENS_PROCESSED.labels(type="input").inc(100)
        metrics.TOKENS_PROCESSED.labels(type="output").inc(50)

    def test_token_throughput_gauge(self):
        """Test token throughput gauge can be set."""
        metrics.TOKEN_THROUGHPUT.labels(type="input").set(1000.5)
        metrics.TOKEN_THROUGHPUT.labels(type="output").set(500.2)

    def test_gpu_memory_gauges(self):
        """Test GPU memory gauges can be set."""
        metrics.GPU_MEMORY_ALLOCATED.set(1024 * 1024 * 100)  # 100 MB
        metrics.GPU_MEMORY_RESERVED.set(1024 * 1024 * 200)   # 200 MB
        metrics.GPU_MEMORY_PEAK.set(1024 * 1024 * 150)       # 150 MB


if __name__ == "__main__":
    unittest.main()

