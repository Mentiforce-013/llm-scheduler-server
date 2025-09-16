"""
Entry point for the batching scheduler server.

This module allows the server to be run directly using `python -m batching_scheduler.server`.
"""

from batching_scheduler.server.main import start_server

if __name__ == "__main__":
    start_server()
