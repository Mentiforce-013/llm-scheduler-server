import logging
import sys
from pythonjsonlogger import jsonlogger

from batching_scheduler.utils.config import ServerConfig


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON log formatter."""
    def add_fields(self, log_record, record, message_dict):
        super(CustomJsonFormatter, self).add_fields(log_record, record, message_dict)
        if not log_record.get("timestamp"):
            log_record["timestamp"] = record.created
        if log_record.get("level"):
            log_record["level"] = log_record["level"].upper()
        else:
            log_record["level"] = record.levelname


def setup_logging(config: ServerConfig):
    """
    Configures structured JSON logging for the application.
    """
    log_level = config.log_level.upper()
    logger = logging.getLogger("batching_scheduler")
    logger.setLevel(log_level)
    
    # Prevent propagation to the root logger
    logger.propagate = False

    # Use a stream handler to output to stdout
    handler = logging.StreamHandler(sys.stdout)
    
    # Use our custom formatter
    formatter = CustomJsonFormatter(
        "%(timestamp)s %(level)s %(name)s %(message)s"
    )
    
    handler.setFormatter(formatter)
    
    # Clear existing handlers and add the new one
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(handler)

    # Configure uvicorn loggers to use the same handler
    uvicorn_loggers = [
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    ]
    for logger_name in uvicorn_loggers:
        uvicorn_logger = logging.getLogger(logger_name)
        uvicorn_logger.propagate = False
        uvicorn_logger.addHandler(handler)

    return logger

if __name__ == '__main__':
    from batching_scheduler.utils.config import config
    # Initialize logging
    setup_logging(config)
    logger = logging.getLogger("batching_scheduler")
