import logging

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, JSONResponse

logger = logging.getLogger(__name__)


def create_vllm_proxy_router(base_url: str) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    async def health():
        # Consider vLLM healthy if /v1/models responds
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{base_url}/v1/models")
            ok = resp.status_code == 200
            return {"status": "ok" if ok else "degraded", "vllm_status": resp.status_code}
        except Exception as e:
            logger.warning("vLLM health check failed: %s", e)
            return JSONResponse(status_code=503, content={"status": "unavailable", "error": str(e)})

    @router.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(request: Request, path: str):
        target = f"{base_url}/v1/{path}"
        method = request.method
        headers = dict(request.headers)
        # Remove host header to avoid mismatches
        headers.pop("host", None)

        async with httpx.AsyncClient(timeout=None) as client:
            if method in ("GET", "DELETE"):
                req = client.build_request(method, target, headers=headers, params=dict(request.query_params))
                r = await client.send(req, stream=True)
            else:
                body = await request.body()
                req = client.build_request(method, target, headers=headers, content=body)
                r = await client.send(req, stream=True)

            async def iter_bytes():
                async for chunk in r.aiter_bytes():
                    yield chunk

            return StreamingResponse(iter_bytes(), status_code=r.status_code, headers={k: v for k, v in r.headers.items() if k.lower() in ("content-type", "cache-control", "transfer-encoding")})

    return router





