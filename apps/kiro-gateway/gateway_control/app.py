"""Protected setup UI and reverse proxy for the integrated Kiro Gateway."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel
from starlette.staticfiles import StaticFiles

from gateway_control.manager import manager
from gateway_control.traffic import traffic_metrics

INTERNAL_GATEWAY_URL = "http://127.0.0.1:29000"
STATIC_DIR = Path(__file__).parent / "static"
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


class LoginRequest(BaseModel):
    """Parameters needed to start Kiro device authorization."""

    provider: str = "organization"
    identity_provider: str = ""
    region: str = "ap-northeast-1"


class BootstrapRequest(BaseModel):
    """Secrets required to claim a fresh instance-local deployment."""

    vmess_uri: str = ""


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Start and stop the packaged child services."""

    await manager.start()
    try:
        yield
    finally:
        await manager.stop()
        await client.aclose()


app = FastAPI(
    title="Kiro Gateway Control",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)
client = httpx.AsyncClient(timeout=None)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def require_api_key(
    authorization: str = Header(default=""),
    x_api_key: str = Header(default=""),
    gateway_session: str = Cookie(default=""),
) -> None:
    """Require the mounted gateway API key for setup APIs."""

    expected = manager.get_api_key()
    supplied = (
        authorization.removeprefix("Bearer ").strip()
        or x_api_key.strip()
        or gateway_session.strip()
    )
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/setup", include_in_schema=False)
async def setup_page() -> FileResponse:
    """Serve the focused one-click setup console."""

    return FileResponse(STATIC_DIR / "index.html")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """Send human visitors to the setup/account switcher."""

    return RedirectResponse(url="/setup", status_code=307)


@app.get("/api/bootstrap/status", include_in_schema=False)
async def bootstrap_status() -> JSONResponse:
    """Expose secret-free first-run authorization progress."""

    components = manager.status()["components"]
    return JSONResponse(
        {
            "configured": manager.is_bootstrapped(),
            "cloudflare_authorized": components["tunnel"]["ready"],
            "kiro_authorized": components["kiro"]["ready"],
            "proxy_required": manager.requires_proxy(),
        }
    )


@app.post("/api/bootstrap", include_in_schema=False)
async def bootstrap(payload: BootstrapRequest, request: Request) -> JSONResponse:
    """Initialize an unclaimed instance using its local writable disk."""

    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    hostname = request.url.hostname or ""
    is_loopback = hostname in {"127.0.0.1", "localhost", "::1"}
    if request.url.scheme != "https" and forwarded_proto != "https" and not is_loopback:
        raise HTTPException(status_code=426, detail="Initial configuration requires HTTPS")
    try:
        api_key = await manager.bootstrap(payload.vmess_uri)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response = JSONResponse({"configured": True, "api_key": api_key})
    response.set_cookie(
        "gateway_session",
        api_key,
        httponly=True,
        secure=True,
        samesite="strict",
        max_age=31_536_000,
    )
    return response


@app.post("/api/cloudflare/authorize", dependencies=[Depends(require_api_key)])
async def authorize_cloudflare() -> JSONResponse:
    """Activate the deployment's pre-provisioned Cloudflare Tunnel."""

    try:
        await manager.authorize_cloudflare()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse({"authorized": True})


@app.get("/api/gateway-key", dependencies=[Depends(require_api_key)])
async def get_gateway_key() -> JSONResponse:
    """Return the API key to an authenticated operator for Cursor setup."""

    return JSONResponse({"api_key": manager.get_api_key()})


@app.get("/api/status", dependencies=[Depends(require_api_key)])
async def get_status() -> JSONResponse:
    """Return a secret-free component and login status snapshot."""

    status = manager.status()
    status["traffic"] = traffic_metrics.snapshot()
    return JSONResponse(status)


@app.post("/api/login/start", dependencies=[Depends(require_api_key)])
async def start_login(payload: LoginRequest) -> JSONResponse:
    """Start Kiro CLI device authorization."""

    try:
        state = await manager.start_login(
            payload.provider,
            payload.identity_provider,
            payload.region,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse({"status": state.status})


@app.get("/healthz", include_in_schema=False)
async def healthz() -> JSONResponse:
    """Return control-plane liveness without exposing configuration."""

    return JSONResponse({"status": "ok"})


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
async def gateway_proxy(path: str, request: Request) -> StreamingResponse:
    """Proxy API traffic to the internal upstream Kiro Gateway."""

    if not manager.is_running("gateway"):
        return JSONResponse(
            {"error": {"message": "Kiro Gateway is not ready; open /setup"}},
            status_code=503,
        )
    target = httpx.URL(f"{INTERNAL_GATEWAY_URL}/{path}", query=request.url.query.encode("utf-8"))
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "host"
    }
    request_body = await request.body()
    traffic_metrics.start_request(len(request_body))
    upstream = client.build_request(
        request.method,
        target,
        headers=headers,
        content=request_body,
    )
    try:
        response = await client.send(upstream, stream=True)
    except httpx.HTTPError:
        traffic_metrics.finish_request(status_code=502, failed=True)
        return JSONResponse(
            {"error": {"message": "Kiro Gateway upstream is unavailable"}},
            status_code=502,
        )
    response_headers = {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }

    async def counted_response() -> AsyncIterator[bytes]:
        """Yield upstream chunks while accounting for emitted traffic."""

        failed = False
        try:
            async for chunk in response.aiter_raw():
                traffic_metrics.add_response_bytes(len(chunk))
                yield chunk
        except httpx.HTTPError:
            failed = True
            raise
        finally:
            await response.aclose()
            traffic_metrics.finish_request(
                status_code=response.status_code,
                failed=failed,
            )

    return StreamingResponse(
        counted_response(),
        status_code=response.status_code,
        headers=response_headers,
    )
