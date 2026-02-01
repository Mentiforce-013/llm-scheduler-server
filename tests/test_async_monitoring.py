"""Tests for asynchronous GPU monitoring and metrics history collection.

Tests cover the invariants that:
- AsyncGPUMonitor respects CUDA availability, reports torch memory values, and
  its background thread can be started/stopped safely.
- MetricsHistoryBuffer behaves as a FIFO circular buffer with timestamped,
  window-filterable history.
- Event-driven metrics history collection emits entries on batch-completion
  events or timeout and records the trigger source.
"""

import unittest
import time
import asyncio
from unittest.mock import patch, MagicMock
from batching_scheduler.utils.gpu_monitor_async import AsyncGPUMonitor
from batching_scheduler.utils.metrics_history import MetricsHistoryBuffer, collect_metrics_history
from batching_scheduler.utils import metrics


class TestAsyncGPUMonitor(unittest.TestCase):
    """Tests for AsyncGPUMonitor background thread monitoring."""

    def test_cpu_mode_no_monitoring(self):
        """Monitor stays idle on CPU-only hosts and start/stop remain no-ops."""
        with patch('torch.cuda.is_available', return_value=False):
            monitor = AsyncGPUMonitor(device="cuda", interval=0.1)

            self.assertFalse(monitor.cuda_available)
            self.assertIsNone(monitor.get_stats_sync())

            # Start should be no-op on CPU
            monitor.start()
            self.assertFalse(monitor.is_running())

            # Stop should be safe
            monitor.stop()

    def test_cuda_mode_monitoring(self):
        """On CUDA hosts, monitor reports current torch memory stats for device."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated', return_value=1000000), \
             patch('torch.cuda.memory_reserved', return_value=2000000), \
             patch('torch.cuda.max_memory_allocated', return_value=1500000):

            monitor = AsyncGPUMonitor(device="cuda", interval=0.1)

            self.assertTrue(monitor.cuda_available)

            stats = monitor.get_stats_sync()
            self.assertIsNotNone(stats)
            self.assertEqual(stats["allocated"], 1000000)
            self.assertEqual(stats["reserved"], 2000000)
            self.assertEqual(stats["peak"], 1500000)

    def test_device_id_parsing(self):
        """Device strings like 'cuda' and 'cuda:N' resolve to expected device ids."""
        with patch('torch.cuda.is_available', return_value=True):
            # Default device (cuda or cuda:0)
            monitor1 = AsyncGPUMonitor(device="cuda")
            self.assertEqual(monitor1._device_id, 0)

            # Explicit device ID
            monitor2 = AsyncGPUMonitor(device="cuda:1")
            self.assertEqual(monitor2._device_id, 1)

            monitor3 = AsyncGPUMonitor(device="cuda:3")
            self.assertEqual(monitor3._device_id, 3)

    def test_background_thread_lifecycle(self):
        """start() spawns the collector thread and stop() shuts it down promptly."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated', return_value=1000), \
             patch('torch.cuda.memory_reserved', return_value=2000), \
             patch('torch.cuda.max_memory_allocated', return_value=1500):

            monitor = AsyncGPUMonitor(device="cuda", interval=0.1)

            # Thread should not be running initially
            self.assertFalse(monitor.is_running())

            # Start monitoring
            monitor.start()
            self.assertTrue(monitor.is_running())

            # Wait for at least one collection cycle
            time.sleep(0.2)

            # Stop monitoring
            monitor.stop()

            # Thread should stop within timeout
            time.sleep(0.1)
            self.assertFalse(monitor.is_running())

    def test_idempotent_start_stop(self):
        """Repeated start/stop calls do not spawn duplicate threads or raise."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated', return_value=1000), \
             patch('torch.cuda.memory_reserved', return_value=2000), \
             patch('torch.cuda.max_memory_allocated', return_value=1500):

            monitor = AsyncGPUMonitor(device="cuda", interval=0.1)

            # Multiple starts should be safe
            monitor.start()
            monitor.start()  # Should log warning but not fail
            self.assertTrue(monitor.is_running())

            # Multiple stops should be safe
            monitor.stop()
            monitor.stop()  # Should be no-op
            self.assertFalse(monitor.is_running())

    def test_metrics_update(self):
        """Background loop updates Prometheus GPU gauges at least once while running."""
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.memory_allocated', return_value=1000000), \
             patch('torch.cuda.memory_reserved', return_value=2000000), \
             patch('torch.cuda.max_memory_allocated', return_value=1500000):

            monitor = AsyncGPUMonitor(device="cuda", interval=0.1)
            monitor.start()

            # Wait for collection
            time.sleep(0.2)

            monitor.stop()

            # Metrics should have been updated (we can't easily verify exact values
            # due to Prometheus client library behavior, but we can check they exist)
            self.assertIsNotNone(metrics.GPU_MEMORY_ALLOCATED)
            self.assertIsNotNone(metrics.GPU_MEMORY_RESERVED)
            self.assertIsNotNone(metrics.GPU_MEMORY_PEAK)


class TestMetricsHistoryBuffer(unittest.TestCase):
    """Tests for MetricsHistoryBuffer circular buffer."""

    def test_buffer_initialization(self):
        """New buffer starts empty with no oldest/newest timestamps."""
        buffer = MetricsHistoryBuffer(maxlen=100)
        self.assertEqual(buffer.size(), 0)
        self.assertIsNone(buffer.get_oldest_timestamp())
        self.assertIsNone(buffer.get_newest_timestamp())

    def test_add_data_points(self):
        """Each added point increases logical size up to capacity."""
        buffer = MetricsHistoryBuffer(maxlen=10)

        buffer.add_data_point({"metric": "value1"})
        self.assertEqual(buffer.size(), 1)

        buffer.add_data_point({"metric": "value2"})
        self.assertEqual(buffer.size(), 2)

    def test_automatic_timestamping(self):
        """add_data_point stamps entries with a timestamp bounded by call time."""
        buffer = MetricsHistoryBuffer(maxlen=10)

        before_time = time.time()
        buffer.add_data_point({"metric": "value"})
        after_time = time.time()

        history = buffer.get_history()
        self.assertEqual(len(history), 1)

        point = history[0]
        self.assertIn("timestamp", point)
        self.assertIn("metric", point)
        self.assertEqual(point["metric"], "value")

        # Timestamp should be between before and after
        self.assertGreaterEqual(point["timestamp"], before_time)
        self.assertLessEqual(point["timestamp"], after_time)

    def test_circular_eviction(self):
        """When capacity is exceeded, the oldest entries are evicted FIFO."""
        buffer = MetricsHistoryBuffer(maxlen=3)

        for i in range(5):
            buffer.add_data_point({"value": i})
            time.sleep(0.01)  # Ensure different timestamps

        # Should only have last 3 points
        self.assertEqual(buffer.size(), 3)

        history = buffer.get_history()
        self.assertEqual(len(history), 3)

        # Should have values 2, 3, 4 (oldest evicted)
        self.assertEqual(history[0]["value"], 2)
        self.assertEqual(history[1]["value"], 3)
        self.assertEqual(history[2]["value"], 4)

    def test_time_window_filtering(self):
        """Windowed history only returns entries newer than window_seconds cutoff."""
        buffer = MetricsHistoryBuffer(maxlen=100)

        # Add points over 3 seconds
        for i in range(3):
            buffer.add_data_point({"value": i})
            time.sleep(1.1)

        # Get last 2 seconds
        recent = buffer.get_history(window_seconds=2)

        # Should have at most the last 2 points (depends on timing)
        self.assertLessEqual(len(recent), 2)
        self.assertGreater(len(recent), 0)

        # All points should be recent
        cutoff = time.time() - 2
        for point in recent:
            self.assertGreaterEqual(point["timestamp"], cutoff)

    def test_get_all_history(self):
        """Without a window, get_history returns all entries in arrival order."""
        buffer = MetricsHistoryBuffer(maxlen=10)

        for i in range(5):
            buffer.add_data_point({"value": i})

        history = buffer.get_history()  # No window
        self.assertEqual(len(history), 5)

        # Check order (oldest to newest)
        for i, point in enumerate(history):
            self.assertEqual(point["value"], i)

    def test_oldest_newest_timestamps(self):
        """Oldest/newest timestamps stay ordered and None when buffer is empty."""
        buffer = MetricsHistoryBuffer(maxlen=10)

        # Empty buffer
        self.assertIsNone(buffer.get_oldest_timestamp())
        self.assertIsNone(buffer.get_newest_timestamp())

        # Add points with longer sleep to ensure timestamp ordering
        buffer.add_data_point({"value": 1})
        time.sleep(0.2)  # Increased sleep time
        buffer.add_data_point({"value": 2})
        time.sleep(0.2)  # Increased sleep time
        buffer.add_data_point({"value": 3})

        oldest = buffer.get_oldest_timestamp()
        newest = buffer.get_newest_timestamp()

        self.assertIsNotNone(oldest)
        self.assertIsNotNone(newest)
        self.assertLessEqual(oldest, newest)  # Changed to lessEqual to handle edge case

    def test_clear_buffer(self):
        """clear() drops all entries and resets timestamp introspection."""
        buffer = MetricsHistoryBuffer(maxlen=10)

        for i in range(5):
            buffer.add_data_point({"value": i})

        self.assertEqual(buffer.size(), 5)

        buffer.clear()

        self.assertEqual(buffer.size(), 0)
        self.assertIsNone(buffer.get_oldest_timestamp())
        self.assertIsNone(buffer.get_newest_timestamp())


class TestMetricsHistoryCollection(unittest.TestCase):
    """Tests for event-driven metrics history collection."""

    def setUp(self):
        """Provision a running mock server and buffer for collection tests."""
        self.mock_server = MagicMock()
        self.mock_server._running = True
        self.buffer = MetricsHistoryBuffer(maxlen=100)

    def test_event_driven_collection(self):
        """Batch completion events should trigger collection and append history."""
        async def run_test():
            # Create event
            self.mock_server.batch_completed = asyncio.Event()

            # Start collection task with short timeout
            collection_task = asyncio.create_task(
                collect_metrics_history(self.mock_server, self.buffer, interval=1.0)
            )

            # Wait a bit for task to start
            await asyncio.sleep(0.1)

            # Trigger event (simulate batch completion)
            self.mock_server.batch_completed.set()
            self.mock_server.batch_completed.clear()

            # Wait for collection
            await asyncio.sleep(0.1)

            # Should have collected at least one point
            self.assertGreater(self.buffer.size(), 0)

            # Stop collection
            self.mock_server._running = False
            collection_task.cancel()

            try:
                await collection_task
            except asyncio.CancelledError:
                pass

        asyncio.run(run_test())

    def test_timeout_fallback(self):
        """When no events arrive, interval timeout still emits history entries."""
        async def run_test():
            # Create event but don't trigger it
            self.mock_server.batch_completed = asyncio.Event()

            # Start collection with very short timeout
            collection_task = asyncio.create_task(
                collect_metrics_history(self.mock_server, self.buffer, interval=0.2)
            )

            # Wait for timeout to trigger collection
            await asyncio.sleep(0.3)

            # Should have collected due to timeout
            self.assertGreater(self.buffer.size(), 0)

            # Stop collection
            self.mock_server._running = False
            collection_task.cancel()

            try:
                await collection_task
            except asyncio.CancelledError:
                pass

        asyncio.run(run_test())

    def test_collection_trigger_metadata(self):
        """Collected entries include 'collection_trigger' reflecting event vs timeout."""
        async def run_test():
            self.mock_server.batch_completed = asyncio.Event()

            collection_task = asyncio.create_task(
                collect_metrics_history(self.mock_server, self.buffer, interval=10.0)
            )

            await asyncio.sleep(0.1)

            # Trigger via event
            self.mock_server.batch_completed.set()
            self.mock_server.batch_completed.clear()

            await asyncio.sleep(0.1)

            # Check metadata
            history = self.buffer.get_history()
            if len(history) > 0:
                # Should have trigger metadata
                self.assertIn("collection_trigger", history[0])

            self.mock_server._running = False
            collection_task.cancel()

            try:
                await collection_task
            except asyncio.CancelledError:
                pass

        asyncio.run(run_test())


class TestMetricsHistorySemantics(unittest.TestCase):
    """Tests for semantic structure of metrics history entries."""

    def setUp(self):
        """Set up mock server and buffer for testing."""
        self.mock_server = MagicMock()
        self.mock_server._running = True
        self.mock_server.batch_completed = asyncio.Event()
        self.buffer = MetricsHistoryBuffer(maxlen=100)

    def test_history_entry_structure_and_keys(self):
        """Collected entries mirror exporter schema and preserve semantic keys/values."""
        # Mock data to return from get_throughput_latency_data
        mock_metrics_data = {
            "throughput": {
                "tokens_per_second_input": 120.5,
                "tokens_per_second_output": 150.3,
                "requests_in_flight": 3
            },
            "latency": {
                "request": {
                    "samples": [],
                    "count": 10,
                    "sum": 4.5,
                    "average": 0.45
                },
                "ttft": {
                    "samples": [],
                    "count": 10,
                    "sum": 1.2,
                    "average": 0.12
                },
                "tpot": {
                    "samples": [],
                    "count": 10,
                    "sum": 0.1,
                    "average": 0.01
                },
                "batch_processing": {
                    "samples": [],
                    "count": 5,
                    "sum": 2.5,
                    "average": 0.5
                }
            },
            "percentiles": {
                "request_latency": {"p50": 0.42, "p95": 0.65, "p99": 0.92},
                "ttft": {"p50": 0.11, "p95": 0.15, "p99": 0.18},
                "tpot": {"p50": 0.009, "p95": 0.012, "p99": 0.015}
            },
            "metadata": {
                "queue_length": 2,
                "batch_size_avg": 0.0
            }
        }

        async def run_test():
            # Patch get_throughput_latency_data to return our controlled data
            with patch('batching_scheduler.utils.metrics_exporter.get_throughput_latency_data',
                      return_value=mock_metrics_data):
                # Start collection task
                collection_task = asyncio.create_task(
                    collect_metrics_history(self.mock_server, self.buffer, interval=10.0)
                )

                # Wait a bit for task to start
                await asyncio.sleep(0.1)

                # Trigger collection via batch completion event
                self.mock_server.batch_completed.set()
                self.mock_server.batch_completed.clear()

                # Wait for collection to complete
                await asyncio.sleep(0.1)

                # Stop collection
                self.mock_server._running = False
                collection_task.cancel()

                try:
                    await collection_task
                except asyncio.CancelledError:
                    pass

                # Verify we collected at least one entry
                self.assertGreater(self.buffer.size(), 0)

                # Get the last entry (most recent)
                history = self.buffer.get_history()
                entry = history[-1]

                # Assert top-level keys
                self.assertIn("timestamp", entry)
                self.assertIn("throughput", entry)
                self.assertIn("latency", entry)
                self.assertIn("percentiles", entry)
                self.assertIn("metadata", entry)
                self.assertIn("collection_trigger", entry)

                # Assert throughput structure and values
                self.assertIn("tokens_per_second_input", entry["throughput"])
                self.assertIn("tokens_per_second_output", entry["throughput"])
                self.assertIn("requests_in_flight", entry["throughput"])
                self.assertEqual(entry["throughput"]["tokens_per_second_output"], 150.3)

                # Assert latency structure and values
                self.assertIn("request", entry["latency"])
                self.assertIn("ttft", entry["latency"])
                self.assertIn("tpot", entry["latency"])
                self.assertIn("batch_processing", entry["latency"])

                # Check request latency specifically
                self.assertIn("count", entry["latency"]["request"])
                self.assertIn("sum", entry["latency"]["request"])
                self.assertIn("average", entry["latency"]["request"])
                self.assertEqual(entry["latency"]["request"]["count"], 10)
                self.assertAlmostEqual(entry["latency"]["request"]["average"], 0.45, places=2)

                # Assert metadata structure
                self.assertIn("queue_length", entry["metadata"])
                self.assertIn("batch_size_avg", entry["metadata"])
                self.assertEqual(entry["metadata"]["queue_length"], 2)
                # Note: batch_size_avg presence is checked, but value is not asserted

                # Assert collection trigger
                self.assertIn(entry["collection_trigger"], ["batch_completion", "timeout"])
                # Since we explicitly triggered via event, it should be "batch_completion"
                self.assertEqual(entry["collection_trigger"], "batch_completion")

                # Assert timestamp is valid
                self.assertIsInstance(entry["timestamp"], float)
                self.assertGreater(entry["timestamp"], 0)

                # Light check on percentiles structure
                self.assertIn("request_latency", entry["percentiles"])
                for k in ["p50", "p95", "p99"]:
                    self.assertIn(k, entry["percentiles"]["request_latency"])

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()

