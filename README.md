# WebServeOAI

A drop-in **OpenAI-compatible HTTP proxy** that puts a public, internet-reachable
URL in front of a **local LM Studio server** without any router configuration
or traditional port forwarding.

```
   ┌────────────┐    HTTPS    ┌────────────────┐    HTTP    ┌──────────────┐
   │  Internet  │ ─────────►  │  WebServeOAI   │ ────────►  │  LM Studio   │
   │  client    │  public URL │  (this script) │  LAN call  │  10.0.0.137  │
   └────────────┘             └────────────────┘            └──────────────┘
                                       ▲
                                       │ Cloudflare quick-tunnel
                                       │ (or ngrok / localhost.run)
```

* Speaks the full OpenAI API surface LM Studio exposes
  (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`,
  plus a generic `/v1/{any}` catch-all).
* Forwards SSE streaming responses untouched, so streaming chat completions
  work end-to-end.
* Authenticates callers with bearer-token API keys you control.
* Substitutes its own API key when talking to LM Studio upstream.
* Brings up a public tunnel on launch — defaults to **Cloudflare's
  quick-tunnel** (no signup, no account, no port-forwarding); also supports
  **ngrok** and **localhost.run**.

## Quick start

```bash
pip install -r requirements.txt
python proxy.py
```

On first launch it will (on Linux/Windows) auto-download the `cloudflared`
binary into `~/.webserveoai/`, then print something like:

```
======================================================================
 WebServeOAI - OpenAI-compatible proxy is up
======================================================================
  Local listener   : http://0.0.0.0:8000
  Upstream (target): http://10.0.0.137:5000/v1
  PUBLIC URL       : https://random-words-1234.trycloudflare.com
  OpenAI base_url  : https://random-words-1234.trycloudflare.com/v1
  Proxy API keys   : 1 configured
======================================================================
```

Use that public URL as the `base_url` of any OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://random-words-1234.trycloudflare.com/v1",
    api_key="sk-webserveoai-change-me-please",
)

print(client.chat.completions.create(
    model="your-loaded-model-id",
    messages=[{"role": "user", "content": "Hello!"}],
).choices[0].message.content)
```

## Configuration

Edit `config.json` (or override anything via env vars):

| Setting | Env var | Default |
|---|---|---|
| `upstream_base_url` | `UPSTREAM_BASE_URL` | `http://10.0.0.137:5000/v1` |
| `upstream_api_key` | `UPSTREAM_API_KEY` | `lm-studio` |
| `proxy_api_keys` | `PROXY_API_KEYS` (comma-sep) | `["sk-webserveoai-change-me-please"]` |
| `listen_host` | `LISTEN_HOST` | `0.0.0.0` |
| `listen_port` | `LISTEN_PORT` | `8000` |
| `tunnel_provider` | `TUNNEL_PROVIDER` | `cloudflared` |
| `ngrok_authtoken` | `NGROK_AUTHTOKEN` | `""` |
| `ngrok_domain` | `NGROK_DOMAIN` | `""` |
| `request_timeout_seconds` | `REQUEST_TIMEOUT` | `600` |
| `log_level` | `LOG_LEVEL` | `info` |

### Tunnel providers

| Value | Notes |
|---|---|
| `cloudflared` | Default. Free, no account. Auto-downloads the binary. URL is ephemeral and changes on every run. |
| `ngrok` | Requires an authtoken from [ngrok.com](https://dashboard.ngrok.com/get-started/your-authtoken). Optional reserved domain. |
| `localhost.run` | Free SSH tunnel. Requires the `ssh` binary. |
| `none` | Don't open a tunnel; only listen on the LAN. |

### **Change the API key before exposing it!**

The default key in `config.json` is a placeholder. Replace it (or set the
`PROXY_API_KEYS` env var) before running the proxy in any environment that
will be reachable from the internet. You can list multiple keys to support
key rotation or per-client scoping.

## Endpoints exposed

* `GET  /` — service info
* `GET  /healthz` — liveness probe
* `GET  /v1/models` and `GET /v1/models/{id}`
* `POST /v1/chat/completions` (streaming + non-streaming)
* `POST /v1/completions`
* `POST /v1/embeddings`
* `*    /v1/{anything-else}` — generic forward, so future LM Studio
  endpoints work without code changes

## Files

```
proxy.py           - main entry point (run this)
tunnel.py          - cloudflared / ngrok / localhost.run manager
config.py          - config loader (JSON + env-var overlay)
config.json        - editable defaults
requirements.txt
```
