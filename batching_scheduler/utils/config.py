import argparse
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseSettings):
    """Manages the server's configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=()  # Allow 'model_' prefix in field names
    )

    # Server configuration
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    log_level: str = "info"

    # Scheduler configuration
    scheduler: str = "naive"
    max_batch_size: int = 32
    batch_timeout: float = 0.1  # seconds
    dynamic_bs_min: int = 1
    dynamic_bs_max: Optional[int] = None
    dynamic_q1: int = 2
    dynamic_timeout_min_ms: float = 2.0
    dynamic_timeout_max_ms: float = 30.0
    dynamic_max_wait_ms: float = 150.0
    dynamic_bs_mid: Optional[int] = None
    dynamic_q2: Optional[int] = None
    dynamic_timeout_mid_ms: Optional[float] = None

    # Model configuration
    model_name: str = "microsoft/DialoGPT-medium"
    tokenizer_name: Optional[str] = None
    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None
    trust_remote_code: bool = False
    device: str = "cuda"

    # vLLM Engine configuration (only used when scheduler="vllm")
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    dtype: str = "auto"  # "auto", "half", "float16", "bfloat16", "float32"
    quantization: Optional[str] = None  # "awq", "gptq", "squeezellm", "fp8"

    # vLLM handoff/proxy modes
    vllm_mode: str = "embed"  # one of: embed | proxy | spawn
    vllm_host: str = "127.0.0.1"
    vllm_port: int = 8001
    vllm_base_url: Optional[str] = None  # if not set, derived from host:port

    # GPU Monitoring (Tier 2: Background thread)
    gpu_monitoring_interval: float = 1.0  # Seconds between GPU memory polls

    # Metrics History (Time-series collection)
    metrics_history_enabled: bool = True
    metrics_history_size: int = 1000      # Max data points in buffer
    metrics_history_interval: float = 5.0  # Max seconds between collections (timeout)


def parse_args() -> ServerConfig:
    """Parses command-line arguments to override default and environment settings."""
    parser = argparse.ArgumentParser(description="Batching Scheduler Server")

    # Server args
    parser.add_argument("--host", type=str, help="Server host")
    parser.add_argument("--port", type=int, help="Server port")
    parser.add_argument("--workers", type=int, help="Number of worker processes")
    parser.add_argument("--log-level", type=str, help="Logging level")

    # Scheduler args
    parser.add_argument("--scheduler", type=str, help="Scheduler type (e.g., 'naive')")
    parser.add_argument("--max-batch-size", type=int, help="Maximum batch size")
    parser.add_argument("--batch-timeout", type=float, help="Batch timeout in seconds")
    parser.add_argument("--dynamic-bs-min", type=int, help="Dynamic scheduler minimum batch size")
    parser.add_argument("--dynamic-bs-max", type=int, help="Dynamic scheduler maximum batch size")
    parser.add_argument("--dynamic-q1", type=int, help="Dynamic scheduler queue threshold 1")
    parser.add_argument("--dynamic-timeout-min-ms", type=float, help="Dynamic scheduler minimum timeout (ms)")
    parser.add_argument("--dynamic-timeout-max-ms", type=float, help="Dynamic scheduler maximum timeout (ms)")
    parser.add_argument("--dynamic-max-wait-ms", type=float, help="Dynamic scheduler max wait cap (ms)")
    parser.add_argument("--dynamic-bs-mid", type=int, help="Dynamic scheduler mid-tier batch size")
    parser.add_argument("--dynamic-q2", type=int, help="Dynamic scheduler queue threshold 2")
    parser.add_argument("--dynamic-timeout-mid-ms", type=float, help="Dynamic scheduler mid-tier timeout (ms)")

    # Model args
    parser.add_argument("--model-name", type=str, help="Name or path of the Hugging Face model")
    parser.add_argument("--tokenizer-name", type=str, help="Name or path of the tokenizer")
    parser.add_argument("--model-revision", type=str, help="Model revision")
    parser.add_argument("--tokenizer-revision", type=str, help="Tokenizer revision")
    parser.add_argument("--trust-remote-code", action="store_true", help="Trust remote code for models")
    parser.add_argument("--device", type=str, help="Device to run the model on (e.g., 'cuda', 'cpu')")

    # vLLM handoff/proxy args
    parser.add_argument("--vllm-mode", type=str, choices=["embed", "proxy", "spawn"], help="vLLM integration mode: embed | proxy | spawn")
    parser.add_argument("--vllm-host", type=str, help="Host for vLLM child/external server (proxy/spawn modes)")
    parser.add_argument("--vllm-port", type=int, help="Port for vLLM child/external server (proxy/spawn modes)")
    parser.add_argument("--vllm-base-url", type=str, help="Base URL for external vLLM server, e.g. http://127.0.0.1:8001 (overrides host/port)")

    args = parser.parse_args()

    # Create a dictionary of provided arguments, filtering out None values
    cli_args = {k: v for k, v in vars(args).items() if v is not None}

    cfg = ServerConfig(**cli_args)
    # Derive base URL if not provided
    if cfg.vllm_base_url is None:
        cfg.vllm_base_url = f"http://{cfg.vllm_host}:{cfg.vllm_port}"
    return cfg


def _get_config() -> ServerConfig:
    """Lazily creates the global config instance."""
    try:
        return parse_args()
    except SystemExit:
        # If arg parsing fails (e.g., in tests), return default config
        return ServerConfig()


# Global config instance (lazy initialization for test compatibility)
config = ServerConfig()
