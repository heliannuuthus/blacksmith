"""Cloudflare Tunnel control-plane provisioning through the official SDK."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from cloudflare import Cloudflare, CloudflareError


class CloudflareProvisioningError(RuntimeError):
    """Actionable failure raised by the Tunnel control plane."""


@dataclass(frozen=True)
class TunnelProvisioningResult:
    """Minimal secret-bearing result returned to the process manager."""

    tunnel_id: str
    token: str


@dataclass(frozen=True)
class CloudflareTunnelConfig:
    """Settings needed to provision one remotely managed Tunnel."""

    api_token: str
    account_id: str
    tunnel_name: str
    hostname: str
    origin_url: str
    tunnel_id: str = ""
    zone_id: str = ""
    zone_name: str = ""

    @classmethod
    def from_env(cls) -> "CloudflareTunnelConfig":
        """Build SDK settings from environment variables."""

        return cls(
            api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
            account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
            tunnel_id=os.getenv("CLOUDFLARE_TUNNEL_ID", "").strip(),
            tunnel_name=os.getenv("CLOUDFLARE_TUNNEL_NAME", "kiro-gateway").strip(),
            hostname=os.getenv("CLOUDFLARE_HOSTNAME", "").strip(),
            origin_url=os.getenv(
                "CLOUDFLARE_ORIGIN_URL",
                "http://127.0.0.1:8080",
            ).strip(),
            zone_id=os.getenv("CLOUDFLARE_ZONE_ID", "").strip(),
            zone_name=os.getenv("CLOUDFLARE_ZONE_NAME", "").strip(),
        )

    def validate(self) -> None:
        """Reject incomplete SDK configuration before making API calls."""

        missing = [
            name
            for name, value in (
                ("CLOUDFLARE_API_TOKEN", self.api_token),
                ("CLOUDFLARE_ACCOUNT_ID", self.account_id),
                ("CLOUDFLARE_TUNNEL_NAME", self.tunnel_name),
                ("CLOUDFLARE_HOSTNAME", self.hostname),
                ("CLOUDFLARE_ORIGIN_URL", self.origin_url),
            )
            if not value
        ]
        if missing:
            raise CloudflareProvisioningError(
                "Cloudflare SDK configuration is incomplete: " + ", ".join(missing)
            )
        if not self.origin_url.startswith(("http://", "https://")):
            raise CloudflareProvisioningError(
                "CLOUDFLARE_ORIGIN_URL must use http:// or https://"
            )


class CloudflareTunnelProvisioner:
    """Create and configure a remotely managed Tunnel idempotently."""

    def __init__(
        self,
        config: Optional[CloudflareTunnelConfig] = None,
        client: Any = None,
    ) -> None:
        self.config = config or CloudflareTunnelConfig.from_env()
        self._injected_client = client

    @classmethod
    def from_env(cls) -> "CloudflareTunnelProvisioner":
        """Create a provisioner using process environment configuration."""

        return cls(CloudflareTunnelConfig.from_env())

    def provision(self) -> TunnelProvisioningResult:
        """Ensure the Tunnel, ingress, DNS record, and connector token exist."""

        self.config.validate()
        client = self._injected_client or Cloudflare(api_token=self.config.api_token)
        try:
            tunnel_id = self.config.tunnel_id or self._find_or_create_tunnel(client)
            self._configure_ingress(client, tunnel_id)
            zone_id = self.config.zone_id or self._find_zone_id(client)
            if zone_id:
                self._upsert_dns(client, zone_id, tunnel_id)
            token = client.zero_trust.tunnels.cloudflared.token.get(
                tunnel_id,
                account_id=self.config.account_id,
            )
        except CloudflareError as exc:
            raise CloudflareProvisioningError(
                "Cloudflare rejected the Tunnel provisioning request"
            ) from exc
        if not isinstance(token, str) or len(token.strip()) < 32:
            raise CloudflareProvisioningError(
                "Cloudflare SDK returned an invalid Tunnel token"
            )
        return TunnelProvisioningResult(tunnel_id=tunnel_id, token=token.strip())

    def _find_or_create_tunnel(self, client: Any) -> str:
        tunnels = client.zero_trust.tunnels.cloudflared.list(
            account_id=self.config.account_id,
            name=self.config.tunnel_name,
            is_deleted=False,
        )
        for tunnel in tunnels:
            if getattr(tunnel, "name", "") == self.config.tunnel_name:
                tunnel_id = getattr(tunnel, "id", "")
                if tunnel_id:
                    return str(tunnel_id)
        tunnel = client.zero_trust.tunnels.cloudflared.create(
            account_id=self.config.account_id,
            name=self.config.tunnel_name,
            config_src="cloudflare",
        )
        tunnel_id = getattr(tunnel, "id", "")
        if not tunnel_id:
            raise CloudflareProvisioningError(
                "Cloudflare SDK created a Tunnel without an ID"
            )
        return str(tunnel_id)

    def _configure_ingress(self, client: Any, tunnel_id: str) -> None:
        client.zero_trust.tunnels.cloudflared.configurations.update(
            tunnel_id,
            account_id=self.config.account_id,
            config={
                "ingress": [
                    {
                        "hostname": self.config.hostname,
                        "service": self.config.origin_url,
                    },
                    {"service": "http_status:404"},
                ]
            },
        )

    def _find_zone_id(self, client: Any) -> str:
        if not self.config.zone_name:
            return ""
        zones = client.zones.list(
            account={"id": self.config.account_id},
            name=self.config.zone_name,
        )
        for zone in zones:
            if getattr(zone, "name", "") == self.config.zone_name:
                return str(getattr(zone, "id", ""))
        raise CloudflareProvisioningError(
            f"Cloudflare zone not found: {self.config.zone_name}"
        )

    def _upsert_dns(self, client: Any, zone_id: str, tunnel_id: str) -> None:
        content = f"{tunnel_id}.cfargotunnel.com"
        records = client.dns.records.list(
            zone_id=zone_id,
            name={"exact": self.config.hostname},
            type="CNAME",
        )
        record = next(iter(records), None)
        values = {
            "zone_id": zone_id,
            "name": self.config.hostname,
            "type": "CNAME",
            "content": content,
            "proxied": True,
            "ttl": 1,
            "comment": "Managed by kiro-gateway",
        }
        record_id = getattr(record, "id", "") if record else ""
        if record_id:
            client.dns.records.edit(str(record_id), **values)
        else:
            client.dns.records.create(**values)
