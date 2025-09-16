import time
import unittest
from unittest.mock import Mock

from batching_scheduler.schedulers.naive import NaiveScheduler
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig


class TestNaiveScheduler(unittest.TestCase):
    """Unit tests for the NaiveScheduler."""

    def setUp(self):
        """Set up a clean scheduler and config for each test."""
        # Mock the global config
        self.mock_config = ServerConfig(
            max_batch_size=4,
            batch_timeout=0.1
        )
        # This is a bit of a hack. In a real app, we'd use dependency injection.
        import batching_scheduler.schedulers.naive
        batching_scheduler.schedulers.naive.config = self.mock_config
        
        self.scheduler = NaiveScheduler()

    def test_add_request(self):
        """Test that requests are added to the queue."""
        self.assertEqual(len(self.scheduler.queue), 0)
        request = Request({"prompt": "test"})
        self.scheduler.add_request(request)
        self.assertEqual(len(self.scheduler.queue), 1)
        self.assertIs(self.scheduler.queue[0], request)

    def test_get_batch_by_size(self):
        """Test that a batch is returned when max_batch_size is reached."""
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
        """Test that a batch is returned when batch_timeout is exceeded."""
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
        """Test that an empty list is returned for an empty queue."""
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 0)
        self.assertEqual(len(batch), 0)

    def test_batch_not_ready(self):
        """Test that no batch is returned if conditions are not met."""
        self.scheduler.add_request(Request({"prompt": "test"}))
        batch, batch_size = self.scheduler.get_batch()
        self.assertEqual(batch_size, 0)
        self.assertEqual(len(self.scheduler.queue), 1)


if __name__ == "__main__":
    unittest.main()
