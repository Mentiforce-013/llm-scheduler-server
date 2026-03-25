import asyncio
import unittest
from unittest.mock import MagicMock, patch

from batching_scheduler.server.server import BatchingServer
from batching_scheduler.utils.config import ServerConfig


class TestServerTimingControl(unittest.IsolatedAsyncioTestCase):
    async def test_add_request_sets_arrival_event(self):
        server = BatchingServer(ServerConfig(device="cpu"))
        server.scheduler = MagicMock()
        server.request_arrived = asyncio.Event()

        self.assertFalse(server.request_arrived.is_set())
        request = await server.add_request({"prompt": "timing wakeup test"})

        server.scheduler.add_request.assert_called_once_with(request)
        self.assertTrue(server.request_arrived.is_set())

    async def test_processing_loop_uses_scheduler_delay_directly(self):
        server = BatchingServer(ServerConfig(device="cpu"))
        server.scheduler = MagicMock()
        server.scheduler.queue = []
        server.scheduler.get_batch.return_value = ([], 0)
        delays = [0.003, 0.007]
        server.scheduler.next_check_delay_s.side_effect = delays
        server.request_arrived = asyncio.Event()
        server.batch_completed = asyncio.Event()
        server._running = True

        observed: list[float] = []

        async def fake_wait_for(awaitable, timeout):
            observed.append(timeout)
            if len(observed) >= len(delays):
                server._running = False
            if hasattr(awaitable, "close"):
                awaitable.close()
            raise asyncio.TimeoutError

        with patch("batching_scheduler.server.server.asyncio.wait_for", side_effect=fake_wait_for):
            await server._processing_loop()

        self.assertEqual(len(observed), 2)
        self.assertAlmostEqual(observed[0], 0.003, places=4)
        self.assertAlmostEqual(observed[1], 0.007, places=4)


if __name__ == "__main__":
    unittest.main()
