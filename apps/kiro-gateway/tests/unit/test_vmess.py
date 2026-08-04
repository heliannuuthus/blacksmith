"""Tests for VMess and VLESS URI conversion."""

from __future__ import annotations

import base64
import json

import pytest

from gateway_control.vmess import (
    VmessConfigError,
    convert_proxy_uri,
    convert_vmess_uri,
    parse_vless_uri,
    parse_vmess_uri,
)


def make_uri(payload: dict[str, object]) -> str:
    """Encode a VMess payload for a test."""

    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"vmess://{encoded}"


def test_parse_websocket_tls_endpoint() -> None:
    """A common WebSocket/TLS share link retains transport settings."""

    endpoint = parse_vmess_uri(
        make_uri(
            {
                "add": "edge.example.com",
                "port": "443",
                "id": "00000000-0000-0000-0000-000000000001",
                "aid": "0",
                "scy": "auto",
                "net": "ws",
                "host": "origin.example.com",
                "path": "/gateway",
                "tls": "tls",
                "sni": "origin.example.com",
                "alpn": "h2,http/1.1",
            }
        )
    )

    assert endpoint.server == "edge.example.com"
    assert endpoint.port == 443
    assert endpoint.network == "ws"
    assert endpoint.tls is True
    assert endpoint.alpn == ("h2", "http/1.1")


def test_convert_builds_mixed_proxy_without_leaking_name() -> None:
    """Generated config exposes one local mixed proxy and a VMess outbound."""

    config = convert_vmess_uri(
        make_uri(
            {
                "ps": "private label",
                "add": "edge.example.com",
                "port": 80,
                "id": "00000000-0000-0000-0000-000000000001",
                "net": "tcp",
            }
        )
    )

    assert config["inbounds"][0]["type"] == "mixed"
    assert config["inbounds"][0]["listen"] == "127.0.0.1"
    assert config["outbounds"][0]["type"] == "vmess"
    assert "private label" not in json.dumps(config)


def test_convert_vless_websocket_tls_endpoint() -> None:
    """A common VLESS WebSocket/TLS link maps to sing-box."""

    uri = (
        "vless://00000000-0000-0000-0000-000000000001@edge.example.com:443"
        "?encryption=none&security=tls&type=ws"
        "&host=origin.example.com&path=%2Fgateway&sni=origin.example.com#node"
    )

    endpoint = parse_vless_uri(uri)
    config = convert_proxy_uri(uri)

    assert endpoint.server == "edge.example.com"
    assert endpoint.path == "/gateway"
    assert config["outbounds"][0]["type"] == "vless"
    assert config["outbounds"][0]["tls"]["server_name"] == "origin.example.com"
    assert config["outbounds"][0]["transport"]["type"] == "ws"
    assert config["outbounds"][0]["transport"]["headers"]["Host"] == "origin.example.com"


def test_convert_vless_reality_endpoint() -> None:
    """VLESS Reality public-key and uTLS options are retained."""

    uri = (
        "vless://00000000-0000-0000-0000-000000000001@203.0.113.10:443"
        "?encryption=none&security=reality&type=tcp&sni=www.example.com"
        "&fp=chrome&pbk=public-key&sid=abcd&flow=xtls-rprx-vision"
    )

    config = convert_proxy_uri(uri)
    outbound = config["outbounds"][0]

    assert outbound["flow"] == "xtls-rprx-vision"
    assert outbound["tls"]["utls"]["fingerprint"] == "chrome"
    assert outbound["tls"]["reality"]["public_key"] == "public-key"
    assert outbound["tls"]["reality"]["short_id"] == "abcd"


def test_split_routing_only_proxies_kiro_and_auth_domains() -> None:
    """Kiro traffic uses the proxy while every unrelated domain is direct."""

    uri = (
        "vless://00000000-0000-0000-0000-000000000001@edge.example.com:443"
        "?encryption=none&security=tls&type=tcp"
    )

    config = convert_proxy_uri(uri)
    rule = config["route"]["rules"][0]

    assert config["outbounds"][0]["tag"] == "proxy-out"
    assert config["outbounds"][1] == {"type": "direct", "tag": "direct"}
    assert "kiro.dev" in rule["domain_suffix"]
    assert "awsapps.com" in rule["domain_suffix"]
    assert "sts.amazonaws.com" in rule["domain"]
    assert config["route"]["final"] == "direct"


def test_extracts_one_proxy_link_from_copied_text() -> None:
    """A single share link can be surrounded by clipboard labels."""

    uri = (
        "vless://00000000-0000-0000-0000-000000000001@edge.example.com:443"
        "?security=tls&type=tcp"
    )

    endpoint = parse_vless_uri(f"节点配置：\n{uri}\n请妥善保管")

    assert endpoint.port == 443


def test_multiple_proxy_links_are_rejected() -> None:
    """Setup rejects ambiguous clipboard content."""

    uri = (
        "vless://00000000-0000-0000-0000-000000000001@edge.example.com:443"
        "?security=tls&type=tcp"
    )

    with pytest.raises(VmessConfigError, match="多条"):
        convert_proxy_uri(f"{uri}\n{uri}")


@pytest.mark.parametrize(
    "uri",
    [
        "https://example.com",
        "vmess://not-json",
        make_uri({"add": "example.com", "id": "uuid"}),
        make_uri({"add": "example.com", "port": 70000, "id": "uuid"}),
    ],
)
def test_invalid_links_are_rejected(uri: str) -> None:
    """Malformed or incomplete VMess links fail closed."""

    with pytest.raises(VmessConfigError):
        parse_vmess_uri(uri)
