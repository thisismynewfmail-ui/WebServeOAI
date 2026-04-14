"""
proxy/server.py – FastAPI application
=====================================
Handles authentication, request forwarding, streaming, and status endpoints.
All /v1/* traffic is proxied verbatim to LMStudio.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

logger = logging.getLogger("webserveoai.server")

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _cfg() -> dict:
    """Return current config from environment (set by main.py)."""
    raw = os.environ.get("WEBSERVEOAI_CONFIG", "{}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


# Headers that must not be forwarded between client ↔ proxy ↔ backend.
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "host", "content-length",
})

# ---------------------------------------------------------------------------
# App lifespan – create / destroy the shared HTTP client
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _cfg()
    timeout = httpx.Timeout(
        connect=10.0,
        read=float(cfg.get("request_timeout", 300)),
        write=60.0,
        pool=10.0,
    )
    limits = httpx.Limits(
        max_connections=cfg.get("max_connections", 100),
        max_keepalive_connections=cfg.get("max_keepalive_connections", 20),
    )
    app.state.http_client = httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        follow_redirects=True,
    )
    logger.info("HTTP client pool initialised")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTP client pool closed")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="WebServeOAI – OpenAI-Compatible Proxy",
    description="Drop-in OpenAI API proxy backed by a local LMStudio instance.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def _is_authorised(request: Request) -> bool:
    cfg = _cfg()
    api_keys: list[str] = cfg.get("api_keys", [])
    if not api_keys:
        return True  # no keys configured → open proxy

    # Standard OpenAI-style Bearer token
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        if auth[7:].strip() in api_keys:
            return True

    # Azure OpenAI-style header
    if request.headers.get("api-key", "") in api_keys:
        return True

    return False


def _auth_error() -> Response:
    body = json.dumps({
        "error": {
            "message": "Incorrect API key provided. Check your Authorization header.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_api_key",
        }
    })
    return Response(content=body, status_code=401, media_type="application/json")


# ---------------------------------------------------------------------------
# Header helpers
# ---------------------------------------------------------------------------

def _forward_headers(request: Request, cfg: dict) -> dict:
    """
    Build the header dict to send to LMStudio.
    - Strip hop-by-hop and client auth headers.
    - Optionally inject an LMStudio API key if configured.
    """
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP
        and k.lower() not in ("authorization", "api-key")
    }

    lm_key = cfg.get("lmstudio_api_key")
    if lm_key:
        headers["Authorization"] = f"Bearer {lm_key}"

    return headers


def _response_headers(raw: dict) -> dict:
    """Strip hop-by-hop headers from the LMStudio response."""
    return {k: v for k, v in raw.items() if k.lower() not in _HOP_BY_HOP}


# ---------------------------------------------------------------------------
# Streaming generator
# ---------------------------------------------------------------------------

async def _stream(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict,
    content: bytes,
) -> AsyncGenerator[bytes, None]:
    """Yield raw bytes from the LMStudio SSE stream."""
    async with client.stream(
        method=method,
        url=url,
        headers=headers,
        content=content,
    ) as resp:
        async for chunk in resp.aiter_bytes(chunk_size=512):
            yield chunk


# ---------------------------------------------------------------------------
# Core proxy logic (shared by all /v1 routes)
# ---------------------------------------------------------------------------

async def _proxy(request: Request, sub_path: str) -> Response:
    if not _is_authorised(request):
        return _auth_error()

    cfg = _cfg()
    base = cfg.get("lmstudio_url", "http://10.0.0.137:5000/v1").rstrip("/")
    path = sub_path.lstrip("/")
    target = f"{base}/{path}" if path else base
    if request.url.query:
        target += f"?{request.url.query}"

    body = await request.body()
    headers = _forward_headers(request, cfg)
    client: httpx.AsyncClient = request.app.state.http_client

    # Detect streaming intent from the JSON body
    is_streaming = False
    if body:
        try:
            is_streaming = bool(json.loads(body).get("stream", False))
        except (json.JSONDecodeError, AttributeError):
            pass

    logger.debug("%s %s → %s (stream=%s)", request.method, request.url.path, target, is_streaming)

    try:
        if is_streaming:
            return StreamingResponse(
                _stream(client, request.method, target, headers, body),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        resp = await client.request(
            method=request.method,
            url=target,
            headers=headers,
            content=body,
        )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=_response_headers(dict(resp.headers)),
            media_type=resp.headers.get("content-type", "application/json"),
        )

    except httpx.ConnectError as exc:
        logger.warning("Cannot reach LMStudio: %s", exc)
        return Response(
            content=json.dumps({
                "error": {
                    "message": (
                        f"Cannot connect to LMStudio at {base}. "
                        "Is LMStudio running with the API server enabled?"
                    ),
                    "type": "proxy_error",
                    "code": "lmstudio_connection_error",
                }
            }),
            status_code=502,
            media_type="application/json",
        )

    except httpx.TimeoutException as exc:
        logger.warning("LMStudio request timed out: %s", exc)
        return Response(
            content=json.dumps({
                "error": {
                    "message": "Request to LMStudio timed out.",
                    "type": "proxy_error",
                    "code": "lmstudio_timeout",
                }
            }),
            status_code=504,
            media_type="application/json",
        )

    except Exception as exc:
        logger.error("Unexpected proxy error: %s", exc, exc_info=True)
        return Response(
            content=json.dumps({
                "error": {
                    "message": f"Proxy error: {exc}",
                    "type": "proxy_error",
                    "code": "proxy_error",
                }
            }),
            status_code=500,
            media_type="application/json",
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible /v1/* routes
# ---------------------------------------------------------------------------

_METHODS = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"]


@app.api_route("/v1", methods=_METHODS, include_in_schema=False)
async def proxy_v1_root(request: Request) -> Response:
    return await _proxy(request, "")


@app.api_route("/v1/{sub_path:path}", methods=_METHODS, include_in_schema=False)
async def proxy_v1(request: Request, sub_path: str) -> Response:
    return await _proxy(request, sub_path)


# ---------------------------------------------------------------------------
# Utility / informational endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["meta"])
async def health() -> JSONResponse:
    """Quick liveness probe."""
    return JSONResponse({"status": "ok", "service": "webserveoai"})


@app.get("/status", tags=["meta"])
async def status(request: Request) -> JSONResponse:
    """Returns proxy config summary and LMStudio reachability."""
    cfg = _cfg()
    base = cfg.get("lmstudio_url", "http://10.0.0.137:5000/v1")
    lm_status = "unknown"
    models: list = []

    client: httpx.AsyncClient = request.app.state.http_client
    try:
        resp = await client.get(f"{base}/models", timeout=5.0)
        if resp.status_code == 200:
            lm_status = "connected"
            data = resp.json()
            models = [m.get("id", "") for m in data.get("data", [])]
        else:
            lm_status = f"http_{resp.status_code}"
    except Exception:
        lm_status = "unreachable"

    return JSONResponse({
        "proxy": {
            "host": cfg.get("proxy_host"),
            "port": cfg.get("proxy_port"),
            "api_keys_configured": len(cfg.get("api_keys", [])),
        },
        "lmstudio": {
            "url": base,
            "status": lm_status,
            "models": models,
        },
    })


# ---------------------------------------------------------------------------
# Status dashboard (root)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    html_path = Path(__file__).parent.parent / "static" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse(content="<h1>WebServeOAI running</h1><p>Visit <a href='/docs'>/docs</a></p>")
