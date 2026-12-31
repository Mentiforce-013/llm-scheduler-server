"""Pass JSON and SSE responses through without buffering the upstream body."""

import logging

import httpx
from anyio import CancelScope
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)


class UpstreamResponse(StreamingResponse):
    """Hold the upstream connection until delivery, failure or cancellation."""

    def __init__(self, upstream: httpx.Response):
        self.upstream = upstream
        # aiter_bytes decodes any compression. Let ASGI handle framing.
        headers = {
            k: v for k, v in upstream.headers.items()
            if k.lower() in {"content-type", "cache-control", "retry-after", "x-request-id"}
        }
        super().__init__(upstream.aiter_bytes(), status_code=upstream.status_code, headers=headers)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Also runs when the downstream disconnects before the first byte.
            with CancelScope(shield=True):
                await self.upstream.aclose()


async def forward(request: Request, path: str):
    client = request.app.state.vllm_http
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in {"host", "connection", "transfer-encoding", "content-length"}
    }
    req = client.build_request(
        request.method, "/tokenize" if path == "tokenize" else f"/v1/{path}", params=request.query_params.multi_items(),
        headers=headers, content=await request.body(),
    )
    try:
        response = await client.send(req, stream=True)
    except httpx.RequestError as exc:
        logger.warning("Failed to reach vLLM: %s", exc)
        raise HTTPException(502, "vLLM is unavailable") from exc
    return UpstreamResponse(response)


def create_vllm_proxy_router() -> APIRouter:
    router = APIRouter()
    router.add_api_route("/v1/{path:path}", forward, methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    return router
