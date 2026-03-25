import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from batching_scheduler.schedulers.base import BaseScheduler
from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig
from batching_scheduler.utils import metrics


@dataclass(frozen=True)
class DynamicPolicy:
    target_batch_size: int
    timeout_ms: float


class DynamicScheduler(BaseScheduler):
    """
    A deterministic, config-driven scheduler that adapts batch size and timeout.

    Policy:
    - Map queue length to (target batch size, timeout) with step thresholds.
    - Release on max wait cap, full batch, or timeout (in that order).
    - FCFS ordering, no reordering.
    """

    def __init__(self, config: ServerConfig):
        self.queue: Deque[Request] = deque()
        # Keep a non-singleton low-load target to preserve accumulation opportunity.
        self.bs_min = max(2, config.dynamic_bs_min)
        self.bs_max = config.dynamic_bs_max or config.max_batch_size
        self.q1 = config.dynamic_q1
        self.timeout_min_ms = config.dynamic_timeout_min_ms
        self.timeout_max_ms = config.dynamic_timeout_max_ms
        self.max_wait_ms = config.dynamic_max_wait_ms

        if self.bs_max < self.bs_min:
            raise ValueError(
                f"Invalid dynamic policy: bs_max ({self.bs_max}) must be >= bs_min ({self.bs_min})."
            )

        # Build a true 3-tier policy by deriving mid-tier defaults when omitted.
        self.bs_mid = (
            config.dynamic_bs_mid
            if config.dynamic_bs_mid is not None
            else (self.bs_min + self.bs_max) // 2
        )
        self.q2 = (
            config.dynamic_q2
            if config.dynamic_q2 is not None
            else max(self.q1 + 1, self.bs_mid)
        )
        self.timeout_mid_ms = (
            config.dynamic_timeout_mid_ms
            if config.dynamic_timeout_mid_ms is not None
            else (self.timeout_min_ms + self.timeout_max_ms) / 2.0
        )

        self._validate_policy()
        self.mid_enabled = True

    def add_request(self, request: Request):
        """Adds a request to the FCFS queue."""
        self.queue.append(request)

    def get_batch(self) -> Tuple[List[Request], int]:
        """
        Forms a batch based on dynamic policy, max wait cap, and FCFS order.

        Returns:
            A tuple containing the list of requests and the batch size.
            Returns an empty list if no batch is ready.
        """
        if not self.queue:
            return [], 0

        queue_len = len(self.queue)
        policy = self._compute_policy(queue_len)
        metrics.DYNAMIC_TARGET_BATCH_SIZE.set(policy.target_batch_size)
        metrics.DYNAMIC_CURRENT_TIMEOUT_MS.set(policy.timeout_ms)

        oldest_age_ms = (
            time.monotonic() - self.queue[0].arrival_time_monotonic
        ) * 1000.0

        if oldest_age_ms >= self.max_wait_ms:
            return self._release_batch(policy.target_batch_size, "max_wait")

        if queue_len >= policy.target_batch_size:
            return self._release_batch(policy.target_batch_size, "full")

        if oldest_age_ms >= policy.timeout_ms:
            return self._release_batch(policy.target_batch_size, "timeout")

        return [], 0

    def has_pending_requests(self) -> bool:
        """Checks if there are any requests in the queue."""
        return len(self.queue) > 0

    def next_check_delay_s(self) -> Optional[float]:
        """
        Returns the delay until dynamic policy can change batch readiness.
        """
        if not self.queue:
            return None

        queue_len = len(self.queue)
        policy = self._compute_policy(queue_len)
        oldest_age_ms = (
            time.monotonic() - self.queue[0].arrival_time_monotonic
        ) * 1000.0

        if oldest_age_ms >= self.max_wait_ms:
            return 0.0
        if queue_len >= policy.target_batch_size:
            return 0.0
        if oldest_age_ms >= policy.timeout_ms:
            return 0.0

        next_deadline_ms = min(self.max_wait_ms, policy.timeout_ms)
        remaining_ms = next_deadline_ms - oldest_age_ms
        return max(0.0, remaining_ms / 1000.0)

    def _compute_policy(self, queue_len: int) -> DynamicPolicy:
        if queue_len < self.q1:
            return DynamicPolicy(self.bs_min, self.timeout_min_ms)
        if queue_len < self.q2:
            return DynamicPolicy(self.bs_mid, self.timeout_mid_ms)
        return DynamicPolicy(self.bs_max, self.timeout_max_ms)

    def _validate_policy(self) -> None:
        if self.q1 < 1:
            raise ValueError(f"Invalid dynamic policy: q1 ({self.q1}) must be >= 1.")
        if self.q2 <= self.q1:
            raise ValueError(
                f"Invalid dynamic policy: q2 ({self.q2}) must be > q1 ({self.q1})."
            )
        if not (self.bs_min <= self.bs_mid <= self.bs_max):
            raise ValueError(
                "Invalid dynamic policy: expected bs_min <= bs_mid <= bs_max, "
                f"got {self.bs_min}, {self.bs_mid}, {self.bs_max}."
            )
        if not (self.timeout_min_ms <= self.timeout_mid_ms <= self.timeout_max_ms):
            raise ValueError(
                "Invalid dynamic policy: expected timeout_min_ms <= timeout_mid_ms <= timeout_max_ms, "
                f"got {self.timeout_min_ms}, {self.timeout_mid_ms}, {self.timeout_max_ms}."
            )
        if self.max_wait_ms <= 0:
            raise ValueError(
                f"Invalid dynamic policy: max_wait_ms ({self.max_wait_ms}) must be > 0."
            )

    def _release_batch(self, target_size: int, reason: str) -> Tuple[List[Request], int]:
        batch_size = min(len(self.queue), target_size)
        batch = [self.queue.popleft() for _ in range(batch_size)]
        metrics.DYNAMIC_RELEASE_REASON.labels(reason=reason).inc()
        return batch, len(batch)
