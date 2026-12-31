"""Account for a completion through the last ASGI response body."""

import time

from batching_scheduler.utils import metrics


class CompletionMetrics:
    """Track both custom and proxied requests, including aborted streams."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] != "/v1/completions"):
            return await self.app(scope, receive, send)

        status = 500
        complete = False
        started = time.monotonic()
        metrics.REQUESTS_IN_FLIGHT.inc()

        async def track_send(message):
            nonlocal status, complete
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                complete = True

        try:
            await self.app(scope, receive, track_send)
        finally:
            request = scope.get("state", {}).get("inference_request")
            if request is not None and not complete:
                request.cancelled = True
            success = complete and 200 <= status < 300 and (request is None or request.error is None)
            metrics.REQUESTS_TOTAL.labels(status="success" if success else "error").inc()
            metrics.REQUEST_LATENCY.observe(time.monotonic() - started)
            metrics.REQUESTS_IN_FLIGHT.dec()
