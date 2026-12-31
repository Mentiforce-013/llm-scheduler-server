import asyncio
import contextlib
import logging
import os
from importlib.util import find_spec
import signal
import sys
from asyncio.subprocess import Process
from typing import List, Optional

logger = logging.getLogger(__name__)


class VLLMSubprocessManager:
    """
    Manages a vLLM OpenAI-compatible API server as a subprocess.

    - Starts child using current Python interpreter
    - Streams stdout/stderr to our logger
    - Provides graceful termination on shutdown
    """

    def __init__(self, host: str, port: int, model_name: str, extra_args: Optional[List[str]] = None):
        self.host = host
        self.port = port
        self.model_name = model_name
        self.extra_args = extra_args or []
        self.process: Optional[Process] = None

    async def start(self):
        if find_spec("vllm") is None:
            raise RuntimeError("Install the optional vLLM runtime with pip install -e '.[vllm]'")
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host", str(self.host),
            "--port", str(self.port),
            "--model", str(self.model_name),
        ] + self.extra_args

        try:
            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=os.environ.copy(),
            )
        except Exception as e:
            # Emit a minimal error to stderr if child cannot be started
            sys.stderr.write(f"Failed to start vLLM child process: {e}\n")
            sys.stderr.flush()
            raise

        # Create tasks to stream vLLM stdout/stderr verbatim
        asyncio.create_task(self._stream_output(self.process.stdout, logging.INFO, "stdout"))
        asyncio.create_task(self._stream_output(self.process.stderr, logging.WARNING, "stderr"))

        # Monitor process health
        asyncio.create_task(self._monitor_process())

    async def _stream_output(self, stream, level: int, stream_name: str):
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                # Write raw bytes directly to the corresponding std stream without prefixes
                try:
                    if stream_name == "stdout":
                        sys.stdout.buffer.write(line)
                        sys.stdout.flush()
                    else:
                        sys.stderr.buffer.write(line)
                        sys.stderr.flush()
                except Exception:
                    # As a fallback, attempt text write
                    text = line.decode(errors="replace")
                    if stream_name == "stdout":
                        sys.stdout.write(text)
                        sys.stdout.flush()
                    else:
                        sys.stderr.write(text)
                        sys.stderr.flush()
        except Exception as e:
            # Do not spam logs; emit a minimal error to stderr
            sys.stderr.write(f"Error streaming {stream_name}: {e}\n")
            sys.stderr.flush()

    async def _monitor_process(self):
        """Monitor the child process and log if it exits unexpectedly."""
        if not self.process:
            return
        try:
            returncode = await self.process.wait()
            # Quiet: do not emit normal exit notices; emit only on abrupt terminations
            if returncode not in (0, -15):
                sys.stderr.write(f"vLLM child process exited with code {returncode}\n")
                sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"Error monitoring vLLM process: {e}\n")
            sys.stderr.flush()

    async def stop(self):
        if not self.process:
            return
        logger.info("Stopping vLLM child (pid=%s)", self.process.pid)
        try:
            self.process.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            return

        try:
            await asyncio.wait_for(self.process.wait(), timeout=20)
        except asyncio.TimeoutError:
            logger.warning("vLLM child did not exit in time; sending SIGKILL")
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
        finally:
            self.process = None


