"""Run the integrated control plane."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn
from dotenv import load_dotenv


def _native_config_dir() -> Path:
    """Return the per-user runtime directory for a frozen application."""

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Kiro Gateway"
    return Path.home() / ".kiro-gateway"


def _migrate_project_state(target: Path) -> None:
    """Copy project-local state once when launching a newly built binary.

    Args:
        target: Stable per-user runtime directory.
    """

    if target.exists() or not getattr(sys, "frozen", False):
        return
    executable = Path(sys.executable).resolve()
    candidates = (
        executable.parent / ".local-data",
        executable.parent.parent / ".local-data",
        Path.cwd() / ".local-data",
    )
    source = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if source:
        shutil.copytree(source, target)


def _load_native_environment(config_dir: Path) -> None:
    """Load the first user-managed standalone environment file.

    Args:
        config_dir: Stable per-user runtime directory.
    """

    executable = Path(sys.executable).resolve()
    candidates = (
        config_dir / ".env.local",
        executable.parent / ".env.local",
        executable.parent.parent / ".env.local",
        Path.cwd() / ".env.local",
    )
    for candidate in candidates:
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            return


def configure_native_runtime() -> None:
    """Set safe standalone defaults before importing either ASGI application."""

    if not getattr(sys, "frozen", False):
        return
    config_dir = _native_config_dir()
    _migrate_project_state(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    _load_native_environment(config_dir)
    os.environ.setdefault("GATEWAY_CONFIG_DIR", str(config_dir))
    os.environ.setdefault("REQUIRE_VMESS", "false")
    os.environ.setdefault("SERVER_HOST", "127.0.0.1")
    os.environ.setdefault("SERVER_PORT", "18080")
    os.environ.setdefault("CLOUDFLARE_ORIGIN_URL", "http://127.0.0.1:18080")
    os.environ.setdefault("KIRO_IDENTITY_PROVIDER", "")
    os.environ.setdefault("KIRO_REGION", "us-east-1")
    os.environ.setdefault("KIRO_API_REGION", "us-east-1")


def run_internal_gateway() -> None:
    """Run the Kiro API child server from the same frozen executable."""

    from main import app

    uvicorn.run(
        app,
        host=os.getenv("SERVER_HOST", "127.0.0.1"),
        port=int(os.getenv("SERVER_PORT", "29000")),
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )


def _open_setup_page(host: str, port: int) -> None:
    """Open the local setup console after the listener has started.

    Args:
        host: Configured listener host.
        port: Configured listener port.
    """

    browser_host = "127.0.0.1" if host == "0.0.0.0" else host
    webbrowser.open(f"http://{browser_host}:{port}/setup")


def main() -> None:
    """Start the public control/reverse-proxy server."""

    configure_native_runtime()
    if "--internal-gateway" in sys.argv:
        run_internal_gateway()
        return

    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("SERVER_PORT", "8080"))
    if getattr(sys, "frozen", False) and "--no-browser" not in sys.argv:
        threading.Timer(1.0, _open_setup_page, args=(host, port)).start()
    application: object = "gateway_control.app:app"
    if getattr(sys, "frozen", False):
        from gateway_control.app import app

        application = app
    uvicorn.run(
        application,
        host=host,
        port=port,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
