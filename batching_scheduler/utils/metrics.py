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
    "Requests released together by the scheduler, prior to model grouping.",
    buckets=[1, 2, 4, 8, 16, 32, 64]
)
TENSOR_BATCH_SIZE = Histogram(
    "batching_scheduler_tensor_batch_size",
    "Input tensor rows per model.generate call.",
    buckets=[1, 2, 4, 8, 16, 32, 64],
)
GENERATE_CALLS_PER_RELEASE = Histogram(
    "batching_scheduler_generate_calls_per_release",
    "Model calls made for one scheduler release, including failed calls.",
    buckets=[0, 1, 2, 4, 8, 16, 32, 64],
)
PROMPT_TRUNCATIONS = Counter(
    "batching_scheduler_prompt_truncations_total",
    "Prompts truncated to the custom engine input limit.",
)
QUEUE_TIME = Histogram(
    "batching_scheduler_queue_time_seconds",
    "Admission to scheduler release, per request.",
    buckets=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60],
)
SERVICE_TIME = Histogram(
    "batching_scheduler_service_time_seconds",
    "Scheduler release to generation group completion, per successful request.",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120],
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
DYNAMIC_TARGET_BATCH_SIZE = Gauge(
    "batching_scheduler_dynamic_target_batch_size",
    "Current target batch size computed by the dynamic scheduler."
)
DYNAMIC_CURRENT_TIMEOUT_MS = Gauge(
    "batching_scheduler_dynamic_current_timeout_ms",
    "Current timeout (ms) computed by the dynamic scheduler."
)
DYNAMIC_RELEASE_REASON = Counter(
    "batching_scheduler_dynamic_release_reason_total",
    "Dynamic scheduler batch release reasons.",
    ["reason"]  # "full", "timeout", "max_wait"
)

# Token-Level Metrics
TTFT = Histogram(
    "batching_scheduler_time_to_first_token_seconds",
    "Time from request admission to the first generated token callback.",
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, float("inf")]
)

TPOT = Histogram(
    "batching_scheduler_time_per_output_token_seconds",
    "Average time per output token generated.",
    buckets=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, float("inf")]
)

TOKENS_PROCESSED = Counter(
    "batching_scheduler_tokens_total",
    "Total tokens processed by the system.",
    ["type"]  # "input" or "output"
)

TOKEN_THROUGHPUT = Gauge(
    "batching_scheduler_token_throughput_per_second",
    "Current token processing throughput.",
    ["type"]  # "input" or "output"
)

GPU_MEMORY_AVAILABLE = Gauge(
    "batching_scheduler_gpu_memory_available", "Whether a CUDA memory sample is available."
)
GPU_UTILIZATION_AVAILABLE = Gauge(
    "batching_scheduler_gpu_utilization_available", "Whether an NVML utilization sample is available."
)

# GPU Memory Metrics
GPU_MEMORY_ALLOCATED = Gauge(
    "batching_scheduler_gpu_memory_allocated_bytes",
    "Current GPU memory allocated by PyTorch."
)

GPU_MEMORY_RESERVED = Gauge(
    "batching_scheduler_gpu_memory_reserved_bytes",
    "Current GPU memory reserved by PyTorch."
)

GPU_MEMORY_PEAK = Gauge(
    "batching_scheduler_gpu_memory_peak_bytes",
    "Peak GPU memory allocated since last reset."
)

# GPU Metrics in MB (for client compatibility)
GPU_MEMORY_ALLOCATED_MB = Gauge(
    "gpu_memory_allocated_mb",
    "Current GPU memory allocated in megabytes."
)

GPU_MEMORY_RESERVED_MB = Gauge(
    "gpu_memory_reserved_mb",
    "Current GPU memory reserved in megabytes."
)

# GPU Utilization (requires pynvml)
GPU_UTILIZATION_PERCENT = Gauge(
    "gpu_utilization_percent",
    "GPU utilization percentage (0-100)."
)
