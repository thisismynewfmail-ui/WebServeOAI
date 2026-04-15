"""Public tunnel manager.

Exposes the locally-bound proxy on a public URL without traditional port
forwarding. Three providers are supported:

  * ``cloudflared`` (default) - Cloudflare "TryCloudflare" quick tunnel.
    No account, no signup, no auth token required. The ``cloudflared``
    binary is downloaded automatically on first use.
  * ``ngrok`` - uses ``pyngrok``. Free tier requires an authtoken
    (set ``ngrok_authtoken`` in config or ``NGROK_AUTHTOKEN`` env var).
  * ``localhost.run`` - free SSH-based tunnel. Requires the ``ssh`` binary
    to be installed locally.

Returns a :class:`Tunnel` object whose ``public_url`` attribute contains
the externally-reachable HTTPS URL once it has been negotiated.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger("webserveoai.tunnel")

CLOUDFLARED_DIR = Path.home() / ".webserveoai"
CLOUDFLARED_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Tunnel:
    provider: str
    public_url: str
    process: Optional[subprocess.Popen] = None
    extra: Optional[object] = None  # e.g. a pyngrok NgrokTunnel handle

    def close(self) -> None:
        if self.process is not None:
            try:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            except Exception:
                pass
        if self.provider == "ngrok" and self.extra is not None:
            try:
                from pyngrok import ngrok

                ngrok.disconnect(self.extra.public_url)
                ngrok.kill()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# cloudflared
# ---------------------------------------------------------------------------


def _cloudflared_download_url() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    base = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    if system == "linux":
        if machine in ("x86_64", "amd64"):
            return base + "cloudflared-linux-amd64"
        if machine in ("aarch64", "arm64"):
            return base + "cloudflared-linux-arm64"
        if machine.startswith("arm"):
            return base + "cloudflared-linux-arm"
    if system == "darwin":
        # The macOS release ships as a .tgz - we let the user install via brew
        # if the binary isn't already on PATH.
        raise RuntimeError(
            "On macOS install cloudflared via `brew install cloudflared` and re-run."
        )
    if system == "windows":
        if "64" in machine:
            return base + "cloudflared-windows-amd64.exe"
        return base + "cloudflared-windows-386.exe"
    raise RuntimeError(f"Unsupported platform for cloudflared: {system}/{machine}")


def _ensure_cloudflared() -> str:
    """Return a path to a working ``cloudflared`` binary, downloading it if needed."""
    on_path = shutil.which("cloudflared")
    if on_path:
        return on_path

    suffix = ".exe" if platform.system().lower() == "windows" else ""
    target = CLOUDFLARED_DIR / f"cloudflared{suffix}"
    if target.exists():
        return str(target)

    url = _cloudflared_download_url()
    log.info("Downloading cloudflared from %s ...", url)
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.rename(target)
    if platform.system().lower() != "windows":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    log.info("cloudflared installed at %s", target)
    return str(target)


_CF_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def _start_cloudflared(local_url: str) -> Tunnel:
    binary = _ensure_cloudflared()
    cmd = [binary, "tunnel", "--no-autoupdate", "--url", local_url]
    log.info("Starting cloudflared quick tunnel: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    public_url_holder: dict = {}

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            log.debug("[cloudflared] %s", line)
            if "public_url" not in public_url_holder:
                m = _CF_URL_RE.search(line)
                if m:
                    public_url_holder["public_url"] = m.group(0)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    deadline = time.time() + 60
    while time.time() < deadline:
        if "public_url" in public_url_holder:
            url = public_url_holder["public_url"]
            return Tunnel(provider="cloudflared", public_url=url, process=proc)
        if proc.poll() is not None:
            raise RuntimeError("cloudflared exited before producing a public URL.")
        time.sleep(0.25)

    proc.terminate()
    raise RuntimeError("Timed out waiting for cloudflared to publish a tunnel URL.")


# ---------------------------------------------------------------------------
# ngrok
# ---------------------------------------------------------------------------


def _start_ngrok(port: int, authtoken: str, domain: str) -> Tunnel:
    try:
        from pyngrok import conf, ngrok
    except ImportError as exc:
        raise RuntimeError(
            "pyngrok is not installed. `pip install pyngrok` to use this provider."
        ) from exc

    if authtoken:
        conf.get_default().auth_token = authtoken

    kwargs = {"addr": port, "proto": "http", "bind_tls": True}
    if domain:
        kwargs["domain"] = domain
    log.info("Starting ngrok tunnel on port %d ...", port)
    handle = ngrok.connect(**kwargs)
    return Tunnel(provider="ngrok", public_url=handle.public_url, extra=handle)


# ---------------------------------------------------------------------------
# localhost.run (SSH)
# ---------------------------------------------------------------------------


_LHR_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life")


def _start_localhost_run(port: int) -> Tunnel:
    if shutil.which("ssh") is None:
        raise RuntimeError("ssh is required for the localhost.run provider.")
    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30",
        "-R", f"80:127.0.0.1:{port}",
        "nokey@localhost.run",
    ]
    log.info("Starting localhost.run SSH tunnel: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    public_url_holder: dict = {}

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log.debug("[localhost.run] %s", line.rstrip())
            if "public_url" not in public_url_holder:
                m = _LHR_URL_RE.search(line)
                if m:
                    public_url_holder["public_url"] = m.group(0)

    threading.Thread(target=_reader, daemon=True).start()

    deadline = time.time() + 30
    while time.time() < deadline:
        if "public_url" in public_url_holder:
            return Tunnel(
                provider="localhost.run",
                public_url=public_url_holder["public_url"],
                process=proc,
            )
        if proc.poll() is not None:
            raise RuntimeError("localhost.run ssh exited before publishing a URL.")
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("Timed out waiting for localhost.run URL.")


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------


def open_tunnel(
    provider: str,
    listen_host: str,
    listen_port: int,
    *,
    ngrok_authtoken: str = "",
    ngrok_domain: str = "",
) -> Optional[Tunnel]:
    provider = (provider or "").lower().strip()
    if provider in ("none", "off", "disabled", ""):
        return None

    # cloudflared wants a routable URL; "0.0.0.0" must become 127.0.0.1
    addr = "127.0.0.1" if listen_host in ("0.0.0.0", "::") else listen_host
    local_url = f"http://{addr}:{listen_port}"

    if provider == "cloudflared":
        return _start_cloudflared(local_url)
    if provider == "ngrok":
        return _start_ngrok(listen_port, ngrok_authtoken, ngrok_domain)
    if provider in ("localhost.run", "localhost-run", "lhr"):
        return _start_localhost_run(listen_port)
    raise ValueError(
        f"Unknown tunnel provider {provider!r}. "
        "Choose one of: cloudflared, ngrok, localhost.run, none."
    )
