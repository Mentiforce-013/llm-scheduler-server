import time
import unittest
from unittest.mock import Mock, patch

from batching_scheduler.schedulers.naive import NaiveScheduler
from batching_scheduler.schedulers.dynamic import DynamicScheduler
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig
from batching_scheduler.utils import metrics


class TestNaiveScheduler(unittest.TestCase):
    """Unit tests for the NaiveScheduler."""

    def setUp(self):
        """Set up a clean scheduler and config for each test."""
        self.mock_config = ServerConfig(
            max_batch_size=4,
            batch_timeout=0.1
        )
        self.scheduler = NaiveScheduler(self.mock_config)

    def test_add_request(self):
        """Adding a request increases queue length and preserves object identity."""
        self.assertEqual(len(self.scheduler.queue), 0)
        request = Request({"prompt": "test"})
        self.scheduler.add_request(request)
        self.assertEqual(len(self.scheduler.queue), 1)
        self.assertIs(self.scheduler.queue[0], request)

    def test_get_batch_by_size(self):
        """When queue hits max_batch_size, get_batch returns that batch and drains queue."""
        requests = [Request({"prompt": f"test {i}"}) for i in range(4)]
        for req in requests:
            self.scheduler.add_request(req)
        
        self.assertEqual(len(self.scheduler.queue), 4)
        batch, batch_size = self.scheduler.get_batch()
        
        self.assertEqual(batch_size, 4)
        self.assertEqual(len(batch), 4)
        self.assertEqual(len(self.scheduler.queue), 0)
        self.assertEqual(batch, requests)

    def test_get_batch_by_timeout(self):
        """After timeout with underfilled queue, get_batch returns queued items anyway."""
        requests = [Request({"prompt": f"test {i}"}) for i in range(3)]
        for req in requests:
            self.scheduler.add_request(req)
            
        # Initially, no batch should be ready
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 0)
        
        # Wait for the timeout
        time.sleep(0.15)
        
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 3)
        self.assertEqual(len(batch), 3)
        self.assertEqual(len(self.scheduler.queue), 0)
        self.assertEqual(batch, requests)

    def test_get_batch_empty_queue(self):
        """Empty queue yields empty batch and zero batch_size."""
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 0)
        self.assertEqual(len(batch), 0)

    def test_batch_not_ready(self):
        """Without size or timeout triggers, get_batch leaves queue intact and returns nothing."""
        self.scheduler.add_request(Request({"prompt": "test"}))
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 0)
        self.assertEqual(len(self.scheduler.queue), 1)

    def test_next_check_delay_empty_queue(self):
        """Without pending requests, scheduler has no release deadline."""
        self.assertIsNone(self.scheduler.next_check_delay_s())

    def test_next_check_delay_full_batch_is_immediate(self):
        """If max batch size is met, delay to next decision is zero."""
        for i in range(4):
            self.scheduler.add_request(Request({"prompt": f"test {i}"}))
        self.assertEqual(self.scheduler.next_check_delay_s(), 0.0)

    def test_next_check_delay_tracks_timeout_remaining(self):
        """Delay is the remaining timeout until oldest request reaches deadline."""
        request = Request({"prompt": "test"})
        request.arrival_time_monotonic = 100.0
        self.scheduler.add_request(request)

        with patch("batching_scheduler.schedulers.naive.time.monotonic", return_value=100.04):
            delay = self.scheduler.next_check_delay_s()

        self.assertIsNotNone(delay)
        assert delay is not None
        self.assertGreater(delay, 0.0)
        self.assertLess(delay, 0.1)

    def _get_histogram_count(self, histogram):
        """Get count value from histogram by parsing collect() output."""
        samples = list(histogram.collect())
        if not samples:
            return 0.0
        for sample in samples[0].samples:
            if "_count" in sample.name:
                return sample.value
        return 0.0

    def test_queue_length_metric_matches_internal_queue(self):
        """
        Test that SCHEDULER_QUEUE_LENGTH metric matches the scheduler's internal queue.
        
        Metrics are updated in BatchingServer; here we simulate that behavior
        by setting SCHEDULER_QUEUE_LENGTH based on the scheduler's queue.
        """
        # Reset gauge to known state
        metrics.SCHEDULER_QUEUE_LENGTH.set(0)
        
        # Assert initial state
        self.assertEqual(len(self.scheduler.queue), 0)
        self.assertEqual(metrics.SCHEDULER_QUEUE_LENGTH._value.get(), 0)
        
        # Add requests and verify metric matches queue length
        for i in range(3):
            request = Request({"prompt": f"test {i}"})
            self.scheduler.add_request(request)
            # Simulate server behavior: update metric based on scheduler state
            metrics.SCHEDULER_QUEUE_LENGTH.set(len(self.scheduler.queue))
            self.assertEqual(
                len(self.scheduler.queue),
                metrics.SCHEDULER_QUEUE_LENGTH._value.get()
            )
        
        # Drain the queue via get_batch() until empty
        # With 3 requests and max_batch_size=4, we need to wait for timeout
        time.sleep(0.15)
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 3)
        # Simulate server behavior: update metric after batch is retrieved
        metrics.SCHEDULER_QUEUE_LENGTH.set(len(self.scheduler.queue))
        self.assertEqual(len(self.scheduler.queue), 0)
        self.assertEqual(metrics.SCHEDULER_QUEUE_LENGTH._value.get(), 0)

    def test_batch_size_histogram_observes_actual_batch_sizes(self):
        """
        Test that BATCH_SIZE histogram records actual batch sizes from NaiveScheduler.
        
        BatchingServer normally calls BATCH_SIZE.observe(batch_size);
        here we simulate that and check the histogram semantics.
        """
        # Record initial histogram state
        initial_count = self._get_histogram_count(metrics.BATCH_SIZE)
        initial_sum = metrics.BATCH_SIZE._sum.get()
        
        # Create 5 requests and add them
        requests = [Request({"prompt": f"test {i}"}) for i in range(5)]
        for req in requests:
            self.scheduler.add_request(req)
        
        # Call get_batch() first time - should return batch of size 4
        batch1, batch_size1 = self.scheduler.get_batch()
        self.assertEqual(batch_size1, 4)
        self.assertEqual(len(batch1), 4)
        
        # Wait for timeout so the remaining request can be batched
        time.sleep(0.15)
        
        # Call get_batch() second time - should return batch of size 1
        batch2, batch_size2 = self.scheduler.get_batch()
        self.assertEqual(batch_size2, 1)
        self.assertEqual(len(batch2), 1)
        
        # Simulate what the server does for BATCH_SIZE
        metrics.BATCH_SIZE.observe(batch_size1)
        metrics.BATCH_SIZE.observe(batch_size2)
        
        # Read final histogram state
        final_count = self._get_histogram_count(metrics.BATCH_SIZE)
        final_sum = metrics.BATCH_SIZE._sum.get()
        
        # Assert deltas
        self.assertEqual(final_count, initial_count + 2)
        self.assertEqual(final_sum, initial_sum + 5)  # 4 + 1


class TestDynamicScheduler(unittest.TestCase):
    """Unit tests for the DynamicScheduler."""

    def setUp(self):
        """Set up a clean scheduler and config for each test."""
        self.mock_config = ServerConfig(
            max_batch_size=6,
            dynamic_bs_min=2,
            dynamic_bs_max=4,
            dynamic_q1=2,
            dynamic_timeout_min_ms=5.0,
            dynamic_timeout_max_ms=50.0,
            dynamic_max_wait_ms=100.0,
            dynamic_bs_mid=3,
            dynamic_q2=4,
            dynamic_timeout_mid_ms=20.0,
        )
        self.scheduler = DynamicScheduler(self.mock_config)

    def test_policy_mapping_step_function(self):
        """Queue length maps to stepwise (batch size, timeout) policy."""
        low = self.scheduler._compute_policy(1)
        self.assertEqual(low.target_batch_size, 2)
        self.assertEqual(low.timeout_ms, 5.0)

        mid = self.scheduler._compute_policy(2)
        self.assertEqual(mid.target_batch_size, 3)
        self.assertEqual(mid.timeout_ms, 20.0)

        high = self.scheduler._compute_policy(5)
        self.assertEqual(high.target_batch_size, 4)
        self.assertEqual(high.timeout_ms, 50.0)

    def test_mid_tier_is_derived_when_not_configured(self):
        """Dynamic scheduler should remain 3-tier even without explicit mid inputs."""
        scheduler = DynamicScheduler(
            ServerConfig(
                max_batch_size=10,
                dynamic_bs_min=2,
                dynamic_bs_max=10,
                dynamic_q1=2,
                dynamic_timeout_min_ms=4.0,
                dynamic_timeout_max_ms=20.0,
                dynamic_max_wait_ms=100.0,
                dynamic_bs_mid=None,
                dynamic_q2=None,
                dynamic_timeout_mid_ms=None,
            )
        )

        self.assertEqual(scheduler.bs_mid, 6)
        self.assertEqual(scheduler.q2, 6)
        self.assertEqual(scheduler.timeout_mid_ms, 12.0)
        self.assertTrue(scheduler.mid_enabled)

        low = scheduler._compute_policy(1)
        mid = scheduler._compute_policy(2)
        high = scheduler._compute_policy(6)
        self.assertEqual(low.target_batch_size, 2)
        self.assertEqual(mid.target_batch_size, 6)
        self.assertEqual(high.target_batch_size, 10)

    def test_invalid_tier_thresholds_raise(self):
        """Non-monotone queue thresholds should fail fast."""
        with self.assertRaises(ValueError):
            DynamicScheduler(
                ServerConfig(
                    max_batch_size=8,
                    dynamic_bs_min=2,
                    dynamic_bs_max=8,
                    dynamic_q1=4,
                    dynamic_timeout_min_ms=4.0,
                    dynamic_timeout_max_ms=20.0,
                    dynamic_max_wait_ms=100.0,
                    dynamic_bs_mid=4,
                    dynamic_q2=4,  # Must be > q1
                    dynamic_timeout_mid_ms=10.0,
                )
            )

    def test_invalid_mid_batch_size_raise(self):
        """Mid batch target must remain between low and high targets."""
        with self.assertRaises(ValueError):
            DynamicScheduler(
                ServerConfig(
                    max_batch_size=8,
                    dynamic_bs_min=2,
                    dynamic_bs_max=8,
                    dynamic_q1=2,
                    dynamic_timeout_min_ms=4.0,
                    dynamic_timeout_max_ms=20.0,
                    dynamic_max_wait_ms=100.0,
                    dynamic_bs_mid=9,  # Must be <= bs_max
                    dynamic_q2=6,
                    dynamic_timeout_mid_ms=10.0,
                )
            )

    def test_release_on_full_batch(self):
        """Queue length reaching target batch size releases immediately."""
        requests = [Request({"prompt": f"test {i}"}) for i in range(3)]
        for req in requests:
            req.arrival_time_monotonic = 0.0
            self.scheduler.add_request(req)

        before = metrics.DYNAMIC_RELEASE_REASON.labels(reason="full")._value.get()
        with patch("batching_scheduler.schedulers.dynamic.time.monotonic", return_value=0.0):
            batch, batch_size = self.scheduler.get_batch()

        after = metrics.DYNAMIC_RELEASE_REASON.labels(reason="full")._value.get()
        self.assertEqual(batch_size, 3)
        self.assertEqual(batch, requests)
        self.assertEqual(after, before + 1)

    def test_release_on_timeout(self):
        """Timeout should release underfilled queue when age exceeds timeout."""
        self.scheduler.bs_min = 2
        self.scheduler.timeout_min_ms = 10.0

        request = Request({"prompt": "test"})
        request.arrival_time_monotonic = 0.0
        self.scheduler.add_request(request)

        before = metrics.DYNAMIC_RELEASE_REASON.labels(reason="timeout")._value.get()
        with patch("batching_scheduler.schedulers.dynamic.time.monotonic", return_value=0.02):
            batch, batch_size = self.scheduler.get_batch()

        after = metrics.DYNAMIC_RELEASE_REASON.labels(reason="timeout")._value.get()
        self.assertEqual(batch_size, 1)
        self.assertEqual(batch, [request])
        self.assertEqual(after, before + 1)

    def test_low_tier_non_singleton_does_not_release_immediately(self):
        """Low tier must keep a non-singleton accumulation opportunity."""
        scheduler = DynamicScheduler(
            ServerConfig(
                max_batch_size=6,
                dynamic_bs_min=1,
                dynamic_bs_max=4,
                dynamic_q1=2,
                dynamic_timeout_min_ms=5.0,
                dynamic_timeout_max_ms=50.0,
                dynamic_max_wait_ms=100.0,
            )
        )
        request = Request({"prompt": "test"})
        request.arrival_time_monotonic = 0.0
        scheduler.add_request(request)

        with patch("batching_scheduler.schedulers.dynamic.time.monotonic", return_value=0.0):
            batch, batch_size = scheduler.get_batch()

        self.assertEqual(batch_size, 0)
        self.assertEqual(len(batch), 0)

    def test_next_check_delay_dynamic_deadline(self):
        """Dynamic scheduler computes delay from policy timeout/max-wait deadlines."""
        request = Request({"prompt": "test"})
        request.arrival_time_monotonic = 0.0
        self.scheduler.add_request(request)

        with patch("batching_scheduler.schedulers.dynamic.time.monotonic", return_value=0.001):
            delay = self.scheduler.next_check_delay_s()

        self.assertIsNotNone(delay)
        assert delay is not None
        self.assertGreater(delay, 0.0)
        self.assertLess(delay, 0.01)

    def test_release_on_max_wait(self):
        """Max wait cap should release even if timeout not reached."""
        self.scheduler.max_wait_ms = 5.0
        self.scheduler.timeout_min_ms = 50.0
        self.scheduler.bs_min = 2

        request = Request({"prompt": "test"})
        request.arrival_time_monotonic = 0.0
        self.scheduler.add_request(request)

        before = metrics.DYNAMIC_RELEASE_REASON.labels(reason="max_wait")._value.get()
        with patch("batching_scheduler.schedulers.dynamic.time.monotonic", return_value=0.01):
            batch, batch_size = self.scheduler.get_batch()

        after = metrics.DYNAMIC_RELEASE_REASON.labels(reason="max_wait")._value.get()
        self.assertEqual(batch_size, 1)
        self.assertEqual(batch, [request])
        self.assertEqual(after, before + 1)


if __name__ == "__main__":
    unittest.main()
