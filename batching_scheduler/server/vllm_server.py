import asyncio
import logging
import time
from typing import Any, Dict, Optional
from vllm import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams

from batching_scheduler.server.request import Request
from batching_scheduler.utils.config import ServerConfig
from batching_scheduler.utils import metrics
from batching_scheduler.utils.gpu_monitor_async import AsyncGPUMonitor
from batching_scheduler.utils.metrics_history import MetricsHistoryBuffer, collect_metrics_history

logger = logging.getLogger(__name__)


class VLLMServer:
    """
    vLLM-powered inference server with non-blocking telemetry instrumentation.

    Architecture:
    - Tier 1 (Sync): Per-request timing via streaming API wrapping
    - Tier 2 (Async): GPU telemetry via AsyncGPUMonitor (separate thread)
    - Correlation: Unified Prometheus endpoint with timestamp labels
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.engine: Optional[AsyncLLMEngine] = None
        self._running = False

        # Sidecar GPU monitoring (separate thread, 1Hz, non-blocking)
        self.gpu_monitor = AsyncGPUMonitor(
            device=config.device,
            interval=config.gpu_monitoring_interval
        )

        # Metrics history buffer (optional)
        self.metrics_history = MetricsHistoryBuffer(
            maxlen=config.metrics_history_size
        ) if config.metrics_history_enabled else None

        self._history_task: Optional[asyncio.Task] = None
        self._last_throughput_update = time.time()
        self._tokens_since_last_update = {"input": 0, "output": 0}

        # Request tracking for streaming
        self._pending_requests: Dict[str, Request] = {}
        self.batch_completed: Optional[asyncio.Event] = None

    async def startup(self):
        """Initialize vLLM AsyncLLMEngine and start telemetry."""
        logger.info("Starting VLLMServer with vLLM AsyncLLMEngine...")

        # Initialize vLLM engine with config params
        engine_args = AsyncEngineArgs(
            model=self.config.model_name,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            max_model_len=self.config.max_model_len,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info(f"vLLM engine loaded: {self.config.model_name}")

        self._running = True
        self.batch_completed = asyncio.Event()

        # Start GPU monitoring (non-blocking, separate thread)
        self.gpu_monitor.start()
        logger.info("GPU monitoring started (1Hz background thread)")

        # Start metrics history collection
        if self.metrics_history:
            self._history_task = asyncio.create_task(
                collect_metrics_history(
                    self,
                    self.metrics_history,
                    self.config.metrics_history_interval
                )
            )

        # Start throughput update loop
        asyncio.create_task(self._throughput_update_loop())

        logger.info("VLLMServer startup complete.")

    async def shutdown(self):
        """Cleanup vLLM engine and telemetry resources."""
        logger.info("Shutting down VLLMServer...")
        self._running = False

        # Stop GPU monitoring
        self.gpu_monitor.stop()

        # Cancel metrics history task
        if self._history_task:
            self._history_task.cancel()
            try:
                await self._history_task
            except asyncio.CancelledError:
                pass

        # Fail remaining requests
        for request in self._pending_requests.values():
            request.set_error(RuntimeError("Server shutting down"))

        logger.info("VLLMServer shutdown complete.")

    async def add_request(self, request_data: Dict[str, Any]) -> Request:
        """
        Add inference request to vLLM and instrument with streaming telemetry.

        This method:
        1. Creates Request object with arrival timestamp
        2. Submits to vLLM AsyncLLMEngine with streaming
        3. Spawns background task to collect streaming metrics
        4. Returns immediately (non-blocking)
        """
        request = Request(request_data)
        self._pending_requests[request.request_id] = request

        # Extract parameters
        prompt = request_data.get("prompt", "")
        max_tokens = request_data.get("max_tokens", 100)
        temperature = request_data.get("temperature", 1.0)

        # Create vLLM sampling params
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # Submit to vLLM (non-blocking, returns immediately)
        # vLLM handles internal queuing and scheduling
        request_id = await self.engine.add_request(
            request_id=request.request_id,
            prompt=prompt,
            sampling_params=sampling_params,
        )

        # Acquire async stream for this request
        stream = self.engine.get_request_stream(request_id)

        # Spawn streaming handler (non-blocking)
        asyncio.create_task(self._handle_streaming_response(request, stream))

        return request

    async def _handle_streaming_response(self, request: Request, stream):
        """
        Background task to collect streaming metrics.

        ⏱️ CRITICAL FOR TTFT: Captures first chunk arrival timestamp!
        """
        first_token_captured = False
        output_text = ""
        output_tokens = 0

        try:
            async for output in stream:
                # Capture TTFT on first chunk
                if not first_token_captured:
                    request.first_token_time = time.time()
                    ttft = request.first_token_time - request.arrival_time
                    metrics.TTFT.observe(ttft)
                    first_token_captured = True

                # Accumulate output
                if output.outputs:
                    output_text = output.outputs[0].text
                    output_tokens = len(output.outputs[0].token_ids)

            # Request completed
            request.completion_time = time.time()

            # Calculate TPOT
            if output_tokens > 1 and request.first_token_time:
                generation_time = request.completion_time - request.first_token_time
                tpot = generation_time / (output_tokens - 1)
                metrics.TPOT.observe(tpot)

            # Track tokens for throughput calculation
            # Note: vLLM doesn't expose input tokens directly, need to tokenize
            # or parse from request_data if pre-tokenized
            request.output_tokens = output_tokens
            self._tokens_since_last_update["output"] += output_tokens

            metrics.TOKENS_PROCESSED.labels(type="output").inc(output_tokens)

            # Build OpenAI-compatible response
            result = {
                "id": request.request_id,
                "object": "text_completion",
                "created": int(request.arrival_time),
                "model": self.config.model_name,
                "choices": [{
                    "text": output_text,
                    "index": 0,
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": request.input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": request.input_tokens + output_tokens,
                }
            }

            # Note: If timestamp correlation is needed, extend metric definitions
            # to include labels. Current metrics are unlabeled histograms.

            request.set_result(result)

        except Exception as e:
            logger.error(f"Streaming error for {request.request_id}: {e}", exc_info=True)
            request.set_error(e)
        finally:
            # Cleanup
            self._pending_requests.pop(request.request_id, None)

            # Signal for metrics collection
            self.batch_completed.set()
            self.batch_completed.clear()

    async def _throughput_update_loop(self):
        """Background loop to update throughput metrics every 1 second."""
        while self._running:
            await asyncio.sleep(1.0)
            self._update_throughput_metrics()

    def _update_throughput_metrics(self):
        """Calculate and expose token throughput metrics."""
        current_time = time.time()
        elapsed = current_time - self._last_throughput_update

        if elapsed >= 1.0:
            for token_type in ["input", "output"]:
                tokens = self._tokens_since_last_update[token_type]
                throughput = tokens / elapsed if elapsed > 0 else 0
                metrics.TOKEN_THROUGHPUT.labels(type=token_type).set(throughput)
                self._tokens_since_last_update[token_type] = 0

            self._last_throughput_update = current_time

    # Compatibility properties for main.py health check
    @property
    def model_manager(self):
        """Mock model_manager for compatibility with main.py health check."""
        class MockModelManager:
            def get_model(self):
                return self.engine if hasattr(self, 'engine') else None
        mock = MockModelManager()
        mock.engine = self.engine
        return mock
