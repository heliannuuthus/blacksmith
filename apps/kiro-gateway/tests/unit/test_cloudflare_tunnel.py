"""Tests for idempotent Cloudflare SDK Tunnel provisioning."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from gateway_control.cloudflare_tunnel import (
    CloudflareProvisioningError,
    CloudflareTunnelConfig,
    CloudflareTunnelProvisioner,
)


def make_client() -> MagicMock:
    """Return a client-shaped SDK mock with iterable paginated responses."""

    client = MagicMock()
    client.zero_trust.tunnels.cloudflared.list.return_value = [
        SimpleNamespace(id="tunnel-id", name="kiro-gateway")
    ]
    client.zero_trust.tunnels.cloudflared.token.get.return_value = "t" * 64
    client.zones.list.return_value = [
        SimpleNamespace(id="zone-id", name="example.com")
    ]
    client.dns.records.list.return_value = []
    return client


def make_config(**overrides: str) -> CloudflareTunnelConfig:
    """Return a complete SDK configuration with optional field overrides."""

    values = {
        "api_token": "api-token",
        "account_id": "account-id",
        "tunnel_name": "kiro-gateway",
        "hostname": "kiro.example.com",
        "origin_url": "http://127.0.0.1:8080",
        "zone_name": "example.com",
    }
    values.update(overrides)
    return CloudflareTunnelConfig(**values)


def test_environment_defaults_do_not_embed_private_dns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require deployment-specific Cloudflare metadata from local settings."""

    for name in (
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_TUNNEL_ID",
        "CLOUDFLARE_HOSTNAME",
        "CLOUDFLARE_ZONE_ID",
        "CLOUDFLARE_ZONE_NAME",
    ):
        monkeypatch.delenv(name, raising=False)

    config = CloudflareTunnelConfig.from_env()

    assert config.account_id == ""
    assert config.tunnel_id == ""
    assert config.hostname == ""
    assert config.zone_id == ""
    assert config.zone_name == ""


def test_provision_reuses_tunnel_and_creates_dns() -> None:
    """Existing named resources are reused and receive remote configuration."""

    client = make_client()
    result = CloudflareTunnelProvisioner(make_config(), client=client).provision()

    assert result.tunnel_id == "tunnel-id"
    assert result.token == "t" * 64
    client.zero_trust.tunnels.cloudflared.create.assert_not_called()
    client.zero_trust.tunnels.cloudflared.configurations.update.assert_called_once_with(
        "tunnel-id",
        account_id="account-id",
        config={
            "ingress": [
                {
                    "hostname": "kiro.example.com",
                    "service": "http://127.0.0.1:8080",
                },
                {"service": "http_status:404"},
            ]
        },
    )
    client.dns.records.create.assert_called_once_with(
        zone_id="zone-id",
        name="kiro.example.com",
        type="CNAME",
        content="tunnel-id.cfargotunnel.com",
        proxied=True,
        ttl=1,
        comment="Managed by kiro-gateway",
    )


def test_provision_uses_explicit_tunnel_and_updates_dns() -> None:
    """Explicit IDs avoid discovery and update an existing CNAME in place."""

    client = make_client()
    client.dns.records.list.return_value = [SimpleNamespace(id="record-id")]
    config = make_config(tunnel_id="explicit-tunnel", zone_id="explicit-zone")

    result = CloudflareTunnelProvisioner(config, client=client).provision()

    assert result.tunnel_id == "explicit-tunnel"
    client.zero_trust.tunnels.cloudflared.list.assert_not_called()
    client.zones.list.assert_not_called()
    client.dns.records.edit.assert_called_once_with(
        "record-id",
        zone_id="explicit-zone",
        name="kiro.example.com",
        type="CNAME",
        content="explicit-tunnel.cfargotunnel.com",
        proxied=True,
        ttl=1,
        comment="Managed by kiro-gateway",
    )


def test_provision_creates_missing_tunnel() -> None:
    """A fresh account receives a remotely managed Tunnel with a stable name."""

    client = make_client()
    client.zero_trust.tunnels.cloudflared.list.return_value = []
    client.zero_trust.tunnels.cloudflared.create.return_value = SimpleNamespace(
        id="new-tunnel"
    )

    result = CloudflareTunnelProvisioner(make_config(), client=client).provision()

    assert result.tunnel_id == "new-tunnel"
    client.zero_trust.tunnels.cloudflared.create.assert_called_once_with(
        account_id="account-id",
        name="kiro-gateway",
        config_src="cloudflare",
    )


def test_provision_rejects_invalid_connector_token() -> None:
    """A malformed SDK response is never persisted as connector authorization."""

    client = make_client()
    client.zero_trust.tunnels.cloudflared.token.get.return_value = "short"

    with pytest.raises(CloudflareProvisioningError, match="invalid Tunnel token"):
        CloudflareTunnelProvisioner(make_config(), client=client).provision()


def test_provision_rejects_missing_account_configuration() -> None:
    """Incomplete privileged SDK configuration fails before network access."""

    config = make_config(account_id="")
    client = make_client()

    with pytest.raises(CloudflareProvisioningError, match="CLOUDFLARE_ACCOUNT_ID"):
        CloudflareTunnelProvisioner(config, client=client).provision()

    client.zero_trust.tunnels.cloudflared.list.assert_not_called()


def test_provision_rejects_invalid_origin_url() -> None:
    """Only HTTP origins accepted by Cloudflare ingress are allowed."""

    config = make_config(origin_url="file:///tmp/gateway.sock")

    with pytest.raises(CloudflareProvisioningError, match="must use http"):
        CloudflareTunnelProvisioner(config, client=make_client()).provision()
