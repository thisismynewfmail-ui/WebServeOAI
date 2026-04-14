"""
WebServeOAI - OpenAI-Compatible Proxy for LMStudio
===================================================
Launches an internet-accessible OpenAI-compatible API endpoint
that forwards requests to a local LMStudio instance.

Usage:
    python main.py
    python main.py --host 0.0.0.0 --port 8000
    python main.py --config /path/to/config.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Default configuration written to disk on first run
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "lmstudio_url": "http://10.0.0.137:5000/v1",
    "proxy_host": "0.0.0.0",
    "proxy_port": 8000,
    "api_keys": [
        "sk-webserveoai-default-key-please-change-me"
    ],
    "lmstudio_api_key": None,       # Optional: forwarded to LMStudio if set
    "request_timeout": 300,         # Seconds to wait for LMStudio response
    "log_level": "info",
    "max_connections": 100,         # httpx connection-pool ceiling
    "max_keepalive_connections": 20
}

CONFIG_PATH = Path("config.json")


def load_or_create_config(config_path: Path) -> dict:
    if not config_path.exists():
        with open(config_path, "w") as fh:
            json.dump(DEFAULT_CONFIG, fh, indent=2)
        print(f"[WebServeOAI] Created default config → {config_path.resolve()}")
        print("[WebServeOAI] IMPORTANT: Change the default API key in config.json before exposing to the Internet!")
        return dict(DEFAULT_CONFIG)

    with open(config_path) as fh:
        cfg = json.load(fh)

    # Merge in any missing keys from defaults (non-destructive upgrade)
    changed = False
    for key, val in DEFAULT_CONFIG.items():
        if key not in cfg:
            cfg[key] = val
            changed = True
    if changed:
        with open(config_path, "w") as fh:
            json.dump(cfg, fh, indent=2)

    return cfg


def setup_logging(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WebServeOAI – LMStudio OpenAI Proxy")
    p.add_argument("--host", default=None, help="Override proxy bind host")
    p.add_argument("--port", type=int, default=None, help="Override proxy port")
    p.add_argument("--config", default=str(CONFIG_PATH), help="Path to config.json")
    p.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    cfg = load_or_create_config(config_path)

    # CLI flags take priority over config file
    if args.host:
        cfg["proxy_host"] = args.host
    if args.port:
        cfg["proxy_port"] = args.port

    setup_logging(cfg.get("log_level", "info"))

    # Share config with the FastAPI app via an environment variable so the
    # worker process (or reload workers) always have access to it.
    os.environ["WEBSERVEOAI_CONFIG"] = json.dumps(cfg)

    log = logging.getLogger("webserveoai")
    log.info("=" * 60)
    log.info("  WebServeOAI – OpenAI-Compatible Proxy")
    log.info("=" * 60)
    log.info(f"  LMStudio backend : {cfg['lmstudio_url']}")
    log.info(f"  Listening on     : http://{cfg['proxy_host']}:{cfg['proxy_port']}")
    log.info(f"  Active API keys  : {len(cfg.get('api_keys', []))}")
    log.info(f"  Status page      : http://localhost:{cfg['proxy_port']}/")
    log.info("=" * 60)

    try:
        import uvicorn
    except ImportError:
        print("ERROR: uvicorn not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    uvicorn.run(
        "proxy.server:app",
        host=cfg["proxy_host"],
        port=cfg["proxy_port"],
        log_level=cfg.get("log_level", "info"),
        reload=args.reload,
        access_log=True,
    )


if __name__ == "__main__":
    main()
