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

    # Model configuration
    model_name: str = "microsoft/DialoGPT-medium"
    tokenizer_name: Optional[str] = None
    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None
    trust_remote_code: bool = False
    device: str = "cuda"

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

    # Model args
    parser.add_argument("--model-name", type=str, help="Name or path of the Hugging Face model")
    parser.add_argument("--tokenizer-name", type=str, help="Name or path of the tokenizer")
    parser.add_argument("--model-revision", type=str, help="Model revision")
    parser.add_argument("--tokenizer-revision", type=str, help="Tokenizer revision")
    parser.add_argument("--trust-remote-code", action="store_true", help="Trust remote code for models")
    parser.add_argument("--device", type=str, help="Device to run the model on (e.g., 'cuda', 'cpu')")

    args = parser.parse_args()

    # Create a dictionary of provided arguments, filtering out None values
    cli_args = {k: v for k, v in vars(args).items() if v is not None}

    return ServerConfig(**cli_args)


def _get_config() -> ServerConfig:
    """Lazily creates the global config instance."""
    try:
        return parse_args()
    except SystemExit:
        # If arg parsing fails (e.g., in tests), return default config
        return ServerConfig()


# Global config instance (lazy initialization for test compatibility)
config = ServerConfig()
