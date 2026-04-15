"""WebServeOAI - public OpenAI-compatible proxy in front of LM Studio.

Run::

    python proxy.py

What it does:

  * Boots a FastAPI server on ``listen_host:listen_port`` (default 0.0.0.0:8000)
    that speaks the OpenAI HTTP API (``/v1/chat/completions``,
    ``/v1/completions``, ``/v1/embeddings``, ``/v1/models``, plus a generic
    catch-all so any future LM Studio endpoint also works).
  * Authenticates incoming requests against the API key list in
    ``config.json`` / ``PROXY_API_KEYS`` env var.
  * Forwards each request to the local LM Studio server
    (``http://10.0.0.137:5000/v1`` by default), substituting the upstream
    API key.
  * Streams Server-Sent Events back to the caller untouched, so streaming
    chat completions work end-to-end.
  * Opens a public tunnel (Cloudflare quick-tunnel by default - no signup,
    no port-forwarding) and prints the public URL the client should target.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from config import Config, load_config
from tunnel import Tunnel, open_tunnel


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("webserveoai")


# ---------------------------------------------------------------------------
# state container
# ---------------------------------------------------------------------------


class State:
    config: Config
    client: httpx.AsyncClient
    tunnel: Optional[Tunnel] = None


state = State()


# ---------------------------------------------------------------------------
# auth helper
# ---------------------------------------------------------------------------


def _check_auth(authorization: Optional[str]) -> None:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Missing bearer token. Send `Authorization: Bearer <key>`.",
                    "type": "invalid_request_error",
                    "code": "missing_api_key",
                }
            },
        )
    presented = authorization.split(" ", 1)[1].strip()
    if presented not in state.config.proxy_api_keys:
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid API key.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )


# ---------------------------------------------------------------------------
# header passthrough helpers
# ---------------------------------------------------------------------------

# Hop-by-hop headers must not be forwarded.
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",  # we substitute our own
}


def _filter_request_headers(req: Request) -> dict:
    out = {}
    for k, v in req.headers.items():
        if k.lower() in _HOP_BY_HOP:
            continue
        out[k] = v
    out["Authorization"] = f"Bearer {state.config.upstream_api_key}"
    return out


def _filter_response_headers(resp: httpx.Response) -> dict:
    out = {}
    for k, v in resp.headers.items():
        if k.lower() in _HOP_BY_HOP:
            continue
        if k.lower() == "content-encoding":
            # httpx already decoded it for us, dropping the header keeps the
            # client from trying to decode the (already-decoded) body again.
            continue
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# core proxy
# ---------------------------------------------------------------------------


async def _proxy(request: Request, upstream_path: str) -> Response:
    url = f"{state.config.upstream_base_url}/{upstream_path.lstrip('/')}"
    body = await request.body()
    headers = _filter_request_headers(request)

    upstream_req = state.client.build_request(
        method=request.method,
        url=url,
        params=dict(request.query_params),
        content=body if body else None,
        headers=headers,
    )

    try:
        upstream_resp = await state.client.send(upstream_req, stream=True)
    except httpx.ConnectError as exc:
        log.error("Upstream connection failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "message": f"Cannot reach LM Studio at {state.config.upstream_base_url}: {exc}",
                    "type": "upstream_unreachable",
                }
            },
        ) from exc
    except httpx.HTTPError as exc:
        log.error("Upstream HTTP error: %s", exc)
        raise HTTPException(
            status_code=502,
            detail={"error": {"message": str(exc), "type": "upstream_error"}},
        ) from exc

    media_type = upstream_resp.headers.get("content-type", "")
    is_stream = media_type.startswith("text/event-stream") or "stream" in media_type

    response_headers = _filter_response_headers(upstream_resp)

    if is_stream:
        async def event_iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk:
                        yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            event_iter(),
            status_code=upstream_resp.status_code,
            headers=response_headers,
            media_type=media_type or "text/event-stream",
        )

    # Non-streaming: buffer the full body, then close upstream.
    try:
        content = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()

    return Response(
        content=content,
        status_code=upstream_resp.status_code,
        headers=response_headers,
        media_type=media_type or None,
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(state.config.request_timeout_seconds, connect=10.0),
        follow_redirects=False,
    )
    try:
        yield
    finally:
        await state.client.aclose()


app = FastAPI(
    title="WebServeOAI",
    description="Public OpenAI-compatible proxy for a local LM Studio server.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "WebServeOAI",
            "upstream": state.config.upstream_base_url,
            "public_url": state.tunnel.public_url if state.tunnel else None,
            "endpoints": [
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/embeddings",
                "/v1/{any}",
            ],
        }
    )


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok"})


# Specific endpoints first (FastAPI routes are matched in declaration order).


@app.api_route("/v1/chat/completions", methods=["POST", "OPTIONS"])
async def chat_completions(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, "chat/completions")


@app.api_route("/v1/completions", methods=["POST", "OPTIONS"])
async def completions(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, "completions")


@app.api_route("/v1/embeddings", methods=["POST", "OPTIONS"])
async def embeddings(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, "embeddings")


@app.api_route("/v1/models", methods=["GET"])
async def list_models(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, "models")


@app.api_route("/v1/models/{model_id:path}", methods=["GET"])
async def get_model(
    model_id: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, f"models/{model_id}")


# Generic v1 catch-all keeps us forward-compatible with anything LM Studio adds.
@app.api_route(
    "/v1/{rest:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def v1_catchall(
    rest: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    _check_auth(authorization)
    return await _proxy(request, rest)


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def _print_banner(public_url: Optional[str]) -> None:
    cfg = state.config
    bar = "=" * 70
    print()
    print(bar)
    print(" WebServeOAI - OpenAI-compatible proxy is up")
    print(bar)
    print(f"  Local listener   : http://{cfg.listen_host}:{cfg.listen_port}")
    print(f"  Upstream (target): {cfg.upstream_base_url}")
    if public_url:
        print(f"  PUBLIC URL       : {public_url}")
        print(f"  OpenAI base_url  : {public_url}/v1")
    else:
        print("  Tunnel           : (disabled - no public URL)")
    print(f"  Proxy API keys   : {len(cfg.proxy_api_keys)} configured")
    print(bar)
    print(" Example client:")
    print()
    print("   from openai import OpenAI")
    print(f"   client = OpenAI(base_url='{public_url or f'http://localhost:{cfg.listen_port}'}/v1',")
    print(f"                   api_key='{cfg.proxy_api_keys[0]}')")
    print("   print(client.chat.completions.create(")
    print("       model='your-loaded-model',")
    print("       messages=[{'role':'user','content':'Hello!'}]).choices[0].message.content)")
    print(bar)
    print()


async def _serve() -> None:
    cfg = state.config
    logging.getLogger().setLevel(cfg.log_level.upper())

    # Bring the tunnel up *before* uvicorn so the banner can show the URL.
    try:
        state.tunnel = open_tunnel(
            cfg.tunnel_provider,
            cfg.listen_host,
            cfg.listen_port,
            ngrok_authtoken=cfg.ngrok_authtoken,
            ngrok_domain=cfg.ngrok_domain,
        )
    except Exception as exc:
        log.warning("Tunnel '%s' failed to start: %s", cfg.tunnel_provider, exc)
        log.warning("Continuing with local-only listener.")
        state.tunnel = None

    public_url = state.tunnel.public_url if state.tunnel else None
    _print_banner(public_url)

    config = uvicorn.Config(
        app,
        host=cfg.listen_host,
        port=cfg.listen_port,
        log_level=cfg.log_level,
        access_log=False,
    )
    server = uvicorn.Server(config)

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()

    def _stop(*_: object) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _stop)
        except NotImplementedError:
            # Windows
            signal.signal(sig, lambda *_a: _stop())

    server_task = asyncio.create_task(server.serve())
    stopper = asyncio.create_task(stop.wait())

    done, pending = await asyncio.wait(
        {server_task, stopper}, return_when=asyncio.FIRST_COMPLETED
    )

    if stopper in done:
        log.info("Shutdown requested, stopping server ...")
        server.should_exit = True
        await server_task

    if state.tunnel is not None:
        log.info("Closing tunnel ...")
        state.tunnel.close()


def main() -> None:
    state.config = load_config()
    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
