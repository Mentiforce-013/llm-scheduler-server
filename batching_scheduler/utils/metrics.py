from prometheus_client import Counter, Gauge, Histogram

# Request Metrics
REQUESTS_IN_FLIGHT = Gauge(
    "batching_scheduler_requests_in_flight",
    "Number of requests currently being processed or in the queue."
)
REQUESTS_TOTAL = Counter(
    "batching_scheduler_requests_total",
    "Total number of requests processed.",
    ["status"]  # Differentiating between 'success' and 'error'
)
REQUEST_LATENCY = Histogram(
    "batching_scheduler_request_latency_seconds",
    "Histogram of request processing latency.",
    buckets=[0.1, 0.5, 1, 2, 5, 10, float("inf")]
)

# Batch Metrics
BATCH_SIZE = Histogram(
    "batching_scheduler_batch_size",
    "Histogram of the number of requests per batch.",
    buckets=[1, 2, 4, 8, 16, 32, 64]
)
BATCH_PROCESSING_LATENCY = Histogram(
    "batching_scheduler_batch_processing_latency_seconds",
    "Histogram of batch processing latency.",
    buckets=[0.1, 0.5, 1, 2, 5, 10, float("inf")]
)

# Scheduler Metrics
SCHEDULER_QUEUE_LENGTH = Gauge(
    "batching_scheduler_queue_length",
    "Current number of requests in the scheduler queue."
)
