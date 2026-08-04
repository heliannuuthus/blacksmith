"""Tests for first-run instance-local configuration."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from gateway_control import app as app_module
from gateway_control import entrypoint as entrypoint_module
from gateway_control import manager as manager_module
from gateway_control.manager import ProcessManager
from gateway_control.traffic import TrafficMetrics
from starlette.requests import Request


def test_source_defaults_do_not_embed_a_concrete_aws_portal() -> None:
    """Prevent organization-specific AWS metadata from entering Git."""

    project_dir = Path(__file__).parents[2]
    source_controlled_defaults = (
        project_dir / "README.md",
        project_dir / "compose.local.yml",
        project_dir / "gateway_control" / "entrypoint.py",
        project_dir / "gateway_control" / "manager.py",
        project_dir / "gateway_control" / "static" / "index.html",
        project_dir / "manual_api_test.py",
        project_dir / "scripts" / "probe_available_models.py",
    )
    concrete_portal = re.compile(
        r"https://d-(?!x{6,})[a-z0-9]+\.awsapps\.com/start",
        re.IGNORECASE,
    )
    concrete_profile = re.compile(
        r"arn:aws[a-z-]*:codewhisperer:[a-z0-9-]+:\d{6,}:profile/[A-Z0-9]+",
        re.IGNORECASE,
    )

    for path in source_controlled_defaults:
        source = path.read_text(encoding="utf-8")
        assert concrete_portal.search(source) is None, path
        assert concrete_profile.search(source) is None, path


def test_login_defaults_are_loaded_from_local_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep private identity metadata configurable instead of source defaults."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv(
        "KIRO_IDENTITY_PROVIDER",
        "https://d-xxxxxxxxxx.awsapps.com/start/",
    )
    monkeypatch.setenv("KIRO_REGION", "eu-west-1")

    settings = ProcessManager().load_settings()

    assert settings == {
        "provider": "organization",
        "identity_provider": "https://d-xxxxxxxxxx.awsapps.com/start/",
        "region": "eu-west-1",
    }


def test_cli_database_uses_macos_application_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The managed CLI must discover credentials written by the macOS build."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("KIRO_CLI_DB_FILE", raising=False)
    monkeypatch.setattr(manager_module.sys, "platform", "darwin")

    manager = ProcessManager()

    assert manager.cli_db_path == (
        tmp_path
        / "kiro-home"
        / "Library"
        / "Application Support"
        / "kiro-cli"
        / "data.sqlite3"
    )


def test_cli_database_uses_xdg_path_on_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux and container deployments keep the Kiro CLI XDG data path."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("KIRO_CLI_DB_FILE", raising=False)
    monkeypatch.setattr(manager_module.sys, "platform", "linux")

    manager = ProcessManager()

    assert manager.cli_db_path == (
        tmp_path / "kiro-home" / ".local" / "share" / "kiro-cli" / "data.sqlite3"
    )


def test_cli_database_path_can_be_overridden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom Kiro CLI storage remains configurable for unusual installations."""

    configured_path = tmp_path / "custom" / "kiro.sqlite3"
    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("KIRO_CLI_DB_FILE", str(configured_path))

    assert ProcessManager().cli_db_path == configured_path


def test_current_kiro_cli_device_output_populates_authorization_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiro CLI 2.16 output gets a usable AWS verification URL fallback."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()
    manager.login_state.status = "waiting"
    settings = {
        "provider": "organization",
        "identity_provider": "https://d-xxxxxxxxxx.awsapps.com/start/",
        "region": "ap-northeast-1",
    }

    manager._update_login_state_from_output(
        "Confirm the following code in the browser\nCode: ABCD-EFGH",
        settings,
    )

    assert manager.login_state.code == "ABCD-EFGH"
    assert (
        manager.login_state.url
        == "https://device.sso.ap-northeast-1.amazonaws.com/"
    )


def test_cli_reported_device_url_wins_over_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A future Kiro CLI URL remains authoritative when it is available."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()
    settings = {
        "provider": "organization",
        "identity_provider": "https://d-xxxxxxxxxx.awsapps.com/start/",
        "region": "ap-northeast-1",
    }

    manager._update_login_state_from_output(
        "Code: ABCD-EFGH\nVerification URL: https://signin.example.test/device",
        settings,
    )

    assert manager.login_state.url == "https://signin.example.test/device"


def make_vmess_uri() -> str:
    """Return a minimal valid VMess share URI."""

    payload = {
        "add": "edge.example.com",
        "port": 443,
        "id": "00000000-0000-0000-0000-000000000001",
        "net": "ws",
        "path": "/gateway",
        "tls": "tls",
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"vmess://{encoded}"


@pytest.mark.asyncio
async def test_bootstrap_writes_owner_only_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-run configuration writes local files and starts configured routes."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()
    starts: list[str] = []

    async def start_sing_box() -> None:
        starts.append("vmess")

    monkeypatch.setattr(manager, "_start_sing_box", start_sing_box)

    api_key = await manager.bootstrap(make_vmess_uri())

    assert manager.is_bootstrapped() is True
    assert starts == ["vmess"]
    assert api_key.startswith("kgw_")
    assert len(api_key) >= 48
    assert manager.vmess_path.stat().st_mode & 0o777 == 0o600
    assert manager.api_key_path.stat().st_mode & 0o777 == 0o600
    assert manager.get_api_key() == api_key


@pytest.mark.asyncio
async def test_direct_bootstrap_needs_no_proxy_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct local mode generates its API key without creating proxy state."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("REQUIRE_VMESS", "false")
    manager = ProcessManager()
    starts: list[str] = []

    async def start_sing_box() -> None:
        starts.append("sing-box")

    monkeypatch.setattr(manager, "_start_sing_box", start_sing_box)

    api_key = await manager.bootstrap()

    assert api_key.startswith("kgw_")
    assert manager.is_bootstrapped() is True
    assert not manager.vmess_path.exists()
    assert starts == []
    assert manager.status()["egress_mode"] == "direct"
    assert manager.status()["components"]["vmess"] == {
        "ready": True,
        "running": True,
        "mode": "direct",
    }


@pytest.mark.asyncio
async def test_direct_gateway_removes_inherited_proxy_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct mode cannot accidentally retain a parent VPN proxy setting."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("REQUIRE_VMESS", "false")
    monkeypatch.setenv("VPN_PROXY_URL", "http://stale-proxy.invalid:1080")
    monkeypatch.setenv(
        "PROFILE_ARN",
        "arn:aws:codewhisperer:us-east-1:123456789012:profile/EXAMPLE",
    )
    monkeypatch.setenv("KIRO_REGION", "eu-west-1")
    manager = ProcessManager()
    manager.cli_db_path.parent.mkdir(parents=True)
    manager.cli_db_path.write_bytes(b"sqlite")
    manager.api_key_path.parent.mkdir(parents=True)
    manager.api_key_path.write_text("kgw_test", encoding="utf-8")
    captured_env: dict[str, str] = {}

    async def spawn(
        name: str,
        command: list[str],
        env: dict[str, str] | None = None,
    ) -> None:
        assert name == "gateway"
        assert command == manager._gateway_command()
        captured_env.update(env or {})

    monkeypatch.setattr(manager, "_spawn", spawn)

    await manager._start_gateway()

    assert "VPN_PROXY_URL" not in captured_env
    assert captured_env["KIRO_CLI_DB_FILE"] == str(manager.cli_db_path)
    assert captured_env["PROFILE_ARN"].endswith(":profile/EXAMPLE")
    assert captured_env["KIRO_REGION"] == "eu-west-1"


@pytest.mark.asyncio
async def test_bootstrap_rejects_invalid_vmess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid proxy input is rejected before generated secrets are written."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()

    with pytest.raises(ValueError):
        await manager.bootstrap("vmess://not-valid")

    assert not manager.api_key_path.exists()


@pytest.mark.asyncio
async def test_bootstrap_cannot_claim_instance_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A claimed instance cannot silently rotate its operator key."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()

    async def start_sing_box() -> None:
        return None

    monkeypatch.setattr(manager, "_start_sing_box", start_sing_box)
    original_key = await manager.bootstrap(make_vmess_uri())

    with pytest.raises(RuntimeError, match="already been configured"):
        await manager.bootstrap(make_vmess_uri())

    assert manager.get_api_key() == original_key


@pytest.mark.asyncio
async def test_cloudflare_authorization_uses_preprovisioned_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-click authorization materializes the deployment token owner-only."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("CLOUDFLARE_TUNNEL_TOKEN", "t" * 64)
    manager = ProcessManager()
    starts: list[str] = []

    async def start_cloudflared() -> None:
        starts.append("tunnel")

    monkeypatch.setattr(manager, "_start_cloudflared", start_cloudflared)
    await manager.authorize_cloudflare()

    assert starts == ["tunnel"]
    assert manager.tunnel_token_path.read_text(encoding="utf-8").strip() == "t" * 64
    assert manager.tunnel_token_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_cloudflare_authorization_provisions_with_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An account API token refreshes the narrow connector token through the SDK."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "account-api-token")
    manager = ProcessManager()
    calls: list[str] = []

    class FakeProvisioner:
        def provision(self) -> object:
            calls.append("sdk")
            return type("Result", (), {"token": "s" * 64})()

    async def start_cloudflared() -> None:
        calls.append("connector")

    monkeypatch.setattr(
        "gateway_control.manager.CloudflareTunnelProvisioner.from_env",
        lambda: FakeProvisioner(),
    )
    monkeypatch.setattr(manager, "_start_cloudflared", start_cloudflared)

    await manager.authorize_cloudflare()

    assert calls == ["sdk", "connector"]
    assert manager.tunnel_token_path.read_text(encoding="utf-8").strip() == "s" * 64


@pytest.mark.asyncio
async def test_cloudflare_authorization_requires_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UI receives an actionable error when no Tunnel token was deployed."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("CLOUDFLARE_TUNNEL_TOKEN", raising=False)
    manager = ProcessManager()

    with pytest.raises(RuntimeError, match="SDK is not configured"):
        await manager.authorize_cloudflare()


@pytest.mark.asyncio
async def test_cloudflare_tunnel_is_held_until_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh public hostname cannot expose an unclaimed setup console."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    manager = ProcessManager()
    manager.tunnel_token_path.parent.mkdir(parents=True)
    manager.tunnel_token_path.write_text("t" * 64, encoding="utf-8")
    starts: list[str] = []

    async def spawn(*args: object, **kwargs: object) -> None:
        starts.append("cloudflared")

    monkeypatch.setattr(manager, "_spawn", spawn)
    await manager._start_cloudflared()

    assert starts == []


@pytest.mark.asyncio
async def test_cloudflare_connector_uses_remote_sdk_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The data-plane connector consumes the token without overriding SDK ingress."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("REQUIRE_VMESS", "false")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "account-api-token")
    manager = ProcessManager()
    manager._write_secret(manager.api_key_path, "kgw_" + ("k" * 48))
    manager._write_secret(manager.tunnel_token_path, "t" * 64)
    commands: list[list[str]] = []

    async def spawn(name: str, command: list[str], **_: object) -> None:
        assert name == "cloudflared"
        commands.append(command)

    monkeypatch.setattr(manager, "_spawn", spawn)
    await manager._start_cloudflared()

    assert commands == [
        [
            manager.cloudflared_binary,
            "tunnel",
            "run",
            "--token-file",
            str(manager.tunnel_token_path),
        ]
    ]
    assert "--url" not in commands[0]


@pytest.mark.asyncio
async def test_preprovisioned_tunnel_token_uses_local_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connector token remains usable without a control-plane API token."""

    monkeypatch.setenv("GATEWAY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("REQUIRE_VMESS", "false")
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setenv("CLOUDFLARE_ORIGIN_URL", "http://127.0.0.1:18080")
    manager = ProcessManager()
    manager._write_secret(manager.api_key_path, "kgw_" + ("k" * 48))
    manager._write_secret(manager.tunnel_token_path, "t" * 64)
    commands: list[list[str]] = []

    async def spawn(name: str, command: list[str], **_: object) -> None:
        assert name == "cloudflared"
        commands.append(command)

    monkeypatch.setattr(manager, "_spawn", spawn)

    await manager._start_cloudflared()

    assert commands[0][-2:] == ["--url", "http://127.0.0.1:18080"]


def test_frozen_gateway_child_reuses_current_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A packaged Gateway starts its API child without an external Python CLI."""

    monkeypatch.setattr(manager_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(manager_module.sys, "executable", "/Applications/kiro-gateway")

    assert ProcessManager._gateway_command() == [
        "/Applications/kiro-gateway",
        "--internal-gateway",
    ]


def test_bundled_connector_is_preferred_over_system_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen build resolves its packaged connector before the user's PATH."""

    bundled = tmp_path / "bin" / "cloudflared"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"bundled")
    monkeypatch.setattr(manager_module.sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.delenv("CLOUDFLARED_BINARY", raising=False)

    assert (
        ProcessManager._component_binary("CLOUDFLARED_BINARY", "cloudflared")
        == str(bundled)
    )


def test_native_runtime_uses_private_app_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frozen startup needs no project checkout or container-mounted config path."""

    monkeypatch.setattr(entrypoint_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(entrypoint_module, "_native_config_dir", lambda: tmp_path)
    monkeypatch.setattr(entrypoint_module, "_migrate_project_state", lambda _: None)
    for name in (
        "GATEWAY_CONFIG_DIR",
        "REQUIRE_VMESS",
        "SERVER_HOST",
        "SERVER_PORT",
        "CLOUDFLARE_ORIGIN_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    entrypoint_module.configure_native_runtime()

    assert os.environ["GATEWAY_CONFIG_DIR"] == str(tmp_path)
    assert os.environ["REQUIRE_VMESS"] == "false"
    assert os.environ["SERVER_HOST"] == "127.0.0.1"
    assert os.environ["SERVER_PORT"] == "18080"
    assert os.environ["CLOUDFLARE_ORIGIN_URL"] == "http://127.0.0.1:18080"


def test_native_environment_prefers_private_app_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stable app directory wins over checkout-local build configuration."""

    config_dir = tmp_path / "config"
    working_dir = tmp_path / "checkout"
    config_dir.mkdir()
    working_dir.mkdir()
    (config_dir / ".env.local").write_text(
        "\n".join(
            (
                "CLOUDFLARE_TUNNEL_NAME=private-config",
                "KIRO_IDENTITY_PROVIDER=https://d-xxxxxxxxxx.awsapps.com/start/",
                "KIRO_REGION=eu-west-1",
                "PROFILE_ARN=arn:aws:codewhisperer:us-east-1:"
                "123456789012:profile/EXAMPLE",
                "",
            )
        ),
        encoding="utf-8",
    )
    (working_dir / ".env.local").write_text(
        "CLOUDFLARE_TUNNEL_NAME=checkout-config\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(working_dir)
    for name in (
        "CLOUDFLARE_TUNNEL_NAME",
        "KIRO_IDENTITY_PROVIDER",
        "KIRO_REGION",
        "PROFILE_ARN",
    ):
        monkeypatch.delenv(name, raising=False)

    entrypoint_module._load_native_environment(config_dir)

    assert os.environ["CLOUDFLARE_TUNNEL_NAME"] == "private-config"
    assert (
        os.environ["KIRO_IDENTITY_PROVIDER"]
        == "https://d-xxxxxxxxxx.awsapps.com/start/"
    )
    assert os.environ["KIRO_REGION"] == "eu-west-1"
    assert os.environ["PROFILE_ARN"].endswith(":profile/EXAMPLE")


@pytest.mark.asyncio
async def test_bootstrap_api_accepts_only_vmess_and_sets_secure_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-run HTTP contract hides generated credentials behind HTTPS."""

    generated_key = "kgw_" + ("k" * 48)

    async def bootstrap(vmess_uri: str) -> str:
        assert vmess_uri == make_vmess_uri()
        return generated_key

    monkeypatch.setattr(app_module.manager, "bootstrap", bootstrap)
    request = Request(
        {
            "type": "http",
            "scheme": "https",
            "method": "POST",
            "path": "/api/bootstrap",
            "headers": [(b"x-forwarded-proto", b"https")],
        }
    )
    response = await app_module.bootstrap(
        app_module.BootstrapRequest(vmess_uri=make_vmess_uri()),
        request,
    )

    assert response.status_code == 200
    assert json.loads(response.body) == {"configured": True, "api_key": generated_key}
    cookie = response.headers["set-cookie"]
    assert "gateway_session=" in cookie
    assert "HttpOnly" in cookie
    assert "Secure" in cookie
    assert "SameSite=strict" in cookie


@pytest.mark.asyncio
async def test_bootstrap_api_accepts_loopback_http_in_direct_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Localhost can securely claim a local-only deployment without TLS."""

    generated_key = "kgw_" + ("d" * 48)

    async def bootstrap(vmess_uri: str) -> str:
        assert vmess_uri == ""
        return generated_key

    monkeypatch.setattr(app_module.manager, "bootstrap", bootstrap)
    request = Request(
        {
            "type": "http",
            "scheme": "http",
            "method": "POST",
            "path": "/api/bootstrap",
            "headers": [(b"host", b"127.0.0.1:18080")],
        }
    )

    response = await app_module.bootstrap(app_module.BootstrapRequest(), request)

    assert response.status_code == 200
    assert json.loads(response.body)["api_key"] == generated_key


@pytest.mark.asyncio
async def test_bootstrap_api_rejects_public_plain_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-loopback first-run requests remain protected by HTTPS enforcement."""

    async def bootstrap(vmess_uri: str) -> str:
        raise AssertionError("Insecure request reached the bootstrap manager")

    monkeypatch.setattr(app_module.manager, "bootstrap", bootstrap)
    request = Request(
        {
            "type": "http",
            "scheme": "http",
            "method": "POST",
            "path": "/api/bootstrap",
            "headers": [(b"host", b"gateway.example.com")],
        }
    )

    with pytest.raises(HTTPException) as exc_info:
        await app_module.bootstrap(app_module.BootstrapRequest(), request)

    assert exc_info.value.status_code == 426


@pytest.mark.asyncio
async def test_cloudflare_api_accepts_secure_session_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one-click Cloudflare action works without exposing a form token."""

    expected_key = "kgw_" + ("k" * 48)
    calls: list[str] = []

    async def authorize_cloudflare() -> None:
        calls.append("authorized")

    monkeypatch.setattr(app_module.manager, "get_api_key", lambda: expected_key)
    monkeypatch.setattr(
        app_module.manager,
        "authorize_cloudflare",
        authorize_cloudflare,
    )
    app_module.require_api_key(
        authorization="",
        x_api_key="",
        gateway_session=expected_key,
    )
    response = await app_module.authorize_cloudflare()

    assert response.status_code == 200
    assert json.loads(response.body) == {"authorized": True}
    assert calls == ["authorized"]


@pytest.mark.asyncio
async def test_cloudflare_api_rejects_unauthenticated_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A public caller cannot activate privileged gateway controls."""

    expected_key = "kgw_" + ("k" * 48)
    monkeypatch.setattr(app_module.manager, "get_api_key", lambda: expected_key)
    with pytest.raises(HTTPException) as exc_info:
        app_module.require_api_key(
            authorization="",
            x_api_key="",
            gateway_session="",
        )

    assert exc_info.value.status_code == 401


def test_traffic_metrics_track_bytes_errors_and_active_requests() -> None:
    """Aggregate traffic counters expose no request content or identifiers."""

    metrics = TrafficMetrics()

    metrics.start_request(1536)
    metrics.add_response_bytes(2048)
    in_flight = metrics.snapshot()
    metrics.finish_request(status_code=429)
    complete = metrics.snapshot()

    assert in_flight["total_requests"] == 1
    assert in_flight["active_requests"] == 1
    assert in_flight["request_bytes"] == 1536
    assert in_flight["response_bytes"] == 2048
    assert complete["active_requests"] == 0
    assert complete["error_responses"] == 1
    assert complete["last_request_at"] is not None
    assert "request_content" not in complete


def test_traffic_metrics_never_allow_negative_counts() -> None:
    """Malformed sizes and duplicate completion cannot corrupt the snapshot."""

    metrics = TrafficMetrics()

    metrics.start_request(-10)
    metrics.add_response_bytes(-20)
    metrics.finish_request(failed=True)
    metrics.finish_request()
    snapshot = metrics.snapshot()

    assert snapshot["request_bytes"] == 0
    assert snapshot["response_bytes"] == 0
    assert snapshot["active_requests"] == 0
    assert snapshot["error_responses"] == 1
