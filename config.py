"""Configuration loader for WebServeOAI.

Loads `config.json` from the project root and overlays any environment
variables (which always win). Returns a single `Config` dataclass that the
rest of the program reads from.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    # python-dotenv is optional at import-time; the program still works
    # with plain environment variables.
    pass


CONFIG_PATH = Path(__file__).parent / "config.json"


@dataclass
class Config:
    upstream_base_url: str = "http://10.0.0.137:5000/v1"
    upstream_api_key: str = "lm-studio"
    proxy_api_keys: List[str] = field(
        default_factory=lambda: ["sk-webserveoai-change-me-please"]
    )
    listen_host: str = "0.0.0.0"
    listen_port: int = 8000
    tunnel_provider: str = "cloudflared"  # cloudflared | ngrok | localhost.run | none
    ngrok_authtoken: str = ""
    ngrok_domain: str = ""
    request_timeout_seconds: int = 600
    log_level: str = "info"


def _split_csv(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def load_config() -> Config:
    data: dict = {}
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    # Drop the human-readable comment field if present.
    data.pop("_comment", None)

    cfg = Config(
        upstream_base_url=data.get("upstream_base_url", Config.upstream_base_url),
        upstream_api_key=data.get("upstream_api_key", Config.upstream_api_key),
        proxy_api_keys=list(data.get("proxy_api_keys", Config().proxy_api_keys)),
        listen_host=data.get("listen_host", Config.listen_host),
        listen_port=int(data.get("listen_port", Config.listen_port)),
        tunnel_provider=data.get("tunnel_provider", Config.tunnel_provider),
        ngrok_authtoken=data.get("ngrok_authtoken", Config.ngrok_authtoken),
        ngrok_domain=data.get("ngrok_domain", Config.ngrok_domain),
        request_timeout_seconds=int(
            data.get("request_timeout_seconds", Config.request_timeout_seconds)
        ),
        log_level=data.get("log_level", Config.log_level),
    )

    # Environment variable overrides (always win).
    cfg.upstream_base_url = os.getenv("UPSTREAM_BASE_URL", cfg.upstream_base_url)
    cfg.upstream_api_key = os.getenv("UPSTREAM_API_KEY", cfg.upstream_api_key)
    if os.getenv("PROXY_API_KEYS"):
        cfg.proxy_api_keys = _split_csv(os.environ["PROXY_API_KEYS"])
    cfg.listen_host = os.getenv("LISTEN_HOST", cfg.listen_host)
    cfg.listen_port = int(os.getenv("LISTEN_PORT", cfg.listen_port))
    cfg.tunnel_provider = os.getenv("TUNNEL_PROVIDER", cfg.tunnel_provider).lower()
    cfg.ngrok_authtoken = os.getenv("NGROK_AUTHTOKEN", cfg.ngrok_authtoken)
    cfg.ngrok_domain = os.getenv("NGROK_DOMAIN", cfg.ngrok_domain)
    cfg.request_timeout_seconds = int(
        os.getenv("REQUEST_TIMEOUT", cfg.request_timeout_seconds)
    )
    cfg.log_level = os.getenv("LOG_LEVEL", cfg.log_level).lower()

    # Strip a trailing slash from the upstream URL so we can join paths cleanly.
    cfg.upstream_base_url = cfg.upstream_base_url.rstrip("/")

    if not cfg.proxy_api_keys:
        raise ValueError(
            "At least one proxy API key must be configured (proxy_api_keys)."
        )

    return cfg
