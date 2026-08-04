"""VMess/VLESS share URI parsing and sing-box configuration generation."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any, Dict
from urllib.parse import parse_qs, unquote, urlsplit


class VmessConfigError(ValueError):
    """Raised when a proxy share URI cannot be converted safely."""


KIRO_PROXY_DOMAIN_SUFFIXES = (
    "kiro.dev",
    "awsapps.com",
)
KIRO_PROXY_DOMAINS = (
    "sts.amazonaws.com",
)
KIRO_PROXY_DOMAIN_REGEXES = (
    r"^(?:oidc|sso|portal\.sso)\.[a-z0-9-]+\.amazonaws\.com$",
    r"^(?:q|codewhisperer|client-telemetry|desktop-release\.q|cognito-identity(?:-fips)?)\.[a-z0-9-]+\.amazonaws\.com$",
)


@dataclass(frozen=True)
class VmessEndpoint:
    """Normalized VMess endpoint settings."""

    server: str
    port: int
    uuid: str
    alter_id: int = 0
    security: str = "auto"
    network: str = "tcp"
    host: str = ""
    path: str = ""
    tls: bool = False
    server_name: str = ""
    alpn: tuple[str, ...] = ()


@dataclass(frozen=True)
class VlessEndpoint:
    """Normalized VLESS endpoint settings."""

    server: str
    port: int
    uuid: str
    network: str = "tcp"
    host: str = ""
    path: str = ""
    security: str = "none"
    server_name: str = ""
    alpn: tuple[str, ...] = ()
    flow: str = ""
    fingerprint: str = ""
    reality_public_key: str = ""
    reality_short_id: str = ""
    allow_insecure: bool = False


def _extract_proxy_uri(value: str, expected_scheme: str | None = None) -> str:
    """Extract exactly one supported share URI from clipboard text."""

    normalized = value.strip()
    normalized = re.sub(
        r"(?i)\b(vmess|vless)%3a%2f%2f",
        lambda match: f"{match.group(1)}://",
        normalized,
    )
    matches = re.findall(
        r"""(?i)(?:vmess|vless)://[^\s"'<>]+""",
        normalized,
    )
    if not matches:
        raise VmessConfigError(
            "请粘贴一条以 vless:// 或 vmess:// 开头的节点分享链接，不支持订阅地址"
        )
    if len(matches) != 1:
        raise VmessConfigError("检测到多条代理节点，请只保留一条分享链接")

    result = matches[0].rstrip("),，。；;]】")
    scheme = result.split(":", 1)[0].lower()
    if expected_scheme and scheme != expected_scheme:
        raise VmessConfigError(f"Expected a {expected_scheme}:// share URI")
    return f"{scheme}://{result[result.find('://') + 3:]}"


def _decode_payload(value: str) -> str:
    """Decode a URL-safe or standard base64 VMess payload."""

    normalized = unquote(value.strip())
    normalized += "=" * (-len(normalized) % 4)
    try:
        return base64.urlsafe_b64decode(normalized.encode("ascii")).decode("utf-8")
    except (UnicodeDecodeError, ValueError) as exc:
        raise VmessConfigError("VMess URI payload is not valid base64 JSON") from exc


def _add_kiro_split_routing(config: Dict[str, Any]) -> Dict[str, Any]:
    """Route only Kiro and its AWS authentication traffic through the proxy."""

    config["outbounds"][0]["tag"] = "proxy-out"
    config["outbounds"].append({"type": "direct", "tag": "direct"})
    config["route"] = {
        "rules": [
            {
                "domain": list(KIRO_PROXY_DOMAINS),
                "domain_suffix": list(KIRO_PROXY_DOMAIN_SUFFIXES),
                "domain_regex": list(KIRO_PROXY_DOMAIN_REGEXES),
                "action": "route",
                "outbound": "proxy-out",
            }
        ],
        "final": "direct",
    }
    return config


def parse_vmess_uri(uri: str) -> VmessEndpoint:
    """Parse the common base64-JSON VMess share URI format.

    Args:
        uri: A VMess share URI containing a base64-encoded JSON object.

    Returns:
        A normalized VMess endpoint.

    Raises:
        VmessConfigError: If the URI is malformed or uses an unsupported form.
    """

    value = _extract_proxy_uri(uri, "vmess")
    payload = _decode_payload(value[len("vmess://") :])
    try:
        raw: Dict[str, Any] = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise VmessConfigError("VMess URI payload is not valid JSON") from exc

    required = ("add", "port", "id")
    missing = [name for name in required if not str(raw.get(name, "")).strip()]
    if missing:
        raise VmessConfigError(f"VMess URI is missing: {', '.join(missing)}")

    try:
        port = int(raw["port"])
        alter_id = int(raw.get("aid") or 0)
    except (TypeError, ValueError) as exc:
        raise VmessConfigError("VMess port and alter ID must be integers") from exc
    if not 1 <= port <= 65535:
        raise VmessConfigError("VMess port must be between 1 and 65535")

    network = str(raw.get("net") or "tcp").lower()
    if network not in {"tcp", "ws", "grpc", "http"}:
        raise VmessConfigError(f"Unsupported VMess transport: {network}")

    alpn_value = raw.get("alpn") or ""
    if isinstance(alpn_value, list):
        alpn = tuple(str(item).strip() for item in alpn_value if str(item).strip())
    else:
        alpn = tuple(item.strip() for item in str(alpn_value).split(",") if item.strip())

    tls_mode = str(raw.get("tls") or "").lower()
    return VmessEndpoint(
        server=str(raw["add"]).strip(),
        port=port,
        uuid=str(raw["id"]).strip(),
        alter_id=alter_id,
        security=str(raw.get("scy") or "auto").strip(),
        network=network,
        host=str(raw.get("host") or "").strip(),
        path=str(raw.get("path") or "").strip(),
        tls=tls_mode in {"tls", "1", "true"},
        server_name=str(raw.get("sni") or raw.get("host") or raw["add"]).strip(),
        alpn=alpn,
    )


def parse_vless_uri(uri: str) -> VlessEndpoint:
    """Parse a standard VLESS share URI, including TLS and Reality options."""

    value = _extract_proxy_uri(uri, "vless")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise VmessConfigError("VLESS 端口必须是 1 到 65535 的整数") from exc
    server = parsed.hostname or ""
    uuid = unquote(parsed.username or "").strip()
    if not server or not port or not uuid:
        raise VmessConfigError("VLESS 链接缺少服务器、端口或 UUID")

    query_values = parse_qs(parsed.query, keep_blank_values=True)
    query = {name: values[-1] for name, values in query_values.items()}
    network = (query.get("type") or "tcp").lower()
    if network not in {"tcp", "ws", "grpc", "http"}:
        raise VmessConfigError(f"暂不支持 VLESS 传输类型：{network}")

    security = (query.get("security") or "none").lower()
    if security not in {"none", "tls", "reality"}:
        raise VmessConfigError(f"暂不支持 VLESS 安全类型：{security}")

    alpn = tuple(
        item.strip()
        for item in (query.get("alpn") or "").split(",")
        if item.strip()
    )
    return VlessEndpoint(
        server=server,
        port=port,
        uuid=uuid,
        network=network,
        host=query.get("host", "").strip(),
        path=unquote(
            query.get("serviceName")
            or query.get("service_name")
            or query.get("path")
            or ""
        ).strip(),
        security=security,
        server_name=(query.get("sni") or query.get("serverName") or server).strip(),
        alpn=alpn,
        flow=query.get("flow", "").strip(),
        fingerprint=query.get("fp", "").strip(),
        reality_public_key=(query.get("pbk") or query.get("publicKey") or "").strip(),
        reality_short_id=(query.get("sid") or query.get("shortId") or "").strip(),
        allow_insecure=(query.get("allowInsecure") or "").lower() in {"1", "true"},
    )


def build_sing_box_config(endpoint: VmessEndpoint, listen_port: int = 1080) -> Dict[str, Any]:
    """Build a minimal sing-box configuration for the VMess endpoint.

    Args:
        endpoint: Normalized VMess endpoint.
        listen_port: Local mixed HTTP/SOCKS proxy port.

    Returns:
        A sing-box JSON configuration dictionary.
    """

    outbound: Dict[str, Any] = {
        "type": "vmess",
        "tag": "vmess-out",
        "server": endpoint.server,
        "server_port": endpoint.port,
        "uuid": endpoint.uuid,
        "security": endpoint.security,
        "alter_id": endpoint.alter_id,
    }

    if endpoint.tls:
        tls: Dict[str, Any] = {
            "enabled": True,
            "server_name": endpoint.server_name,
        }
        if endpoint.alpn:
            tls["alpn"] = list(endpoint.alpn)
        outbound["tls"] = tls

    if endpoint.network == "ws":
        transport: Dict[str, Any] = {
            "type": "ws",
            "path": endpoint.path or "/",
        }
        if endpoint.host:
            transport["headers"] = {"Host": endpoint.host}
        outbound["transport"] = transport
    elif endpoint.network == "grpc":
        outbound["transport"] = {
            "type": "grpc",
            "service_name": endpoint.path.lstrip("/"),
        }
    elif endpoint.network == "http":
        transport = {"type": "http", "path": endpoint.path or "/"}
        if endpoint.host:
            transport["host"] = [endpoint.host]
        outbound["transport"] = transport

    return _add_kiro_split_routing({
        "log": {"level": "warn", "timestamp": True},
        "inbounds": [
            {
                "type": "mixed",
                "tag": "mixed-in",
                "listen": "127.0.0.1",
                "listen_port": listen_port,
            }
        ],
        "outbounds": [outbound],
    })


def build_vless_sing_box_config(
    endpoint: VlessEndpoint,
    listen_port: int = 1080,
) -> Dict[str, Any]:
    """Build a sing-box configuration for a VLESS endpoint."""

    outbound: Dict[str, Any] = {
        "type": "vless",
        "tag": "proxy-out",
        "server": endpoint.server,
        "server_port": endpoint.port,
        "uuid": endpoint.uuid,
    }
    if endpoint.flow:
        outbound["flow"] = endpoint.flow

    if endpoint.security in {"tls", "reality"}:
        tls: Dict[str, Any] = {
            "enabled": True,
            "server_name": endpoint.server_name,
            "insecure": endpoint.allow_insecure,
        }
        if endpoint.alpn:
            tls["alpn"] = list(endpoint.alpn)
        if endpoint.fingerprint:
            tls["utls"] = {
                "enabled": True,
                "fingerprint": endpoint.fingerprint,
            }
        if endpoint.security == "reality":
            if not endpoint.reality_public_key:
                raise VmessConfigError("VLESS Reality 链接缺少 public key（pbk）")
            tls["reality"] = {
                "enabled": True,
                "public_key": endpoint.reality_public_key,
                "short_id": endpoint.reality_short_id,
            }
        outbound["tls"] = tls

    if endpoint.network == "ws":
        transport: Dict[str, Any] = {
            "type": "ws",
            "path": endpoint.path or "/",
        }
        if endpoint.host:
            transport["headers"] = {"Host": endpoint.host}
        outbound["transport"] = transport
    elif endpoint.network == "grpc":
        outbound["transport"] = {
            "type": "grpc",
            "service_name": endpoint.path.lstrip("/"),
        }
    elif endpoint.network == "http":
        transport = {"type": "http", "path": endpoint.path or "/"}
        if endpoint.host:
            transport["host"] = [endpoint.host]
        outbound["transport"] = transport

    return _add_kiro_split_routing({
        "log": {"level": "warn", "timestamp": True},
        "inbounds": [
            {
                "type": "mixed",
                "tag": "mixed-in",
                "listen": "127.0.0.1",
                "listen_port": listen_port,
            }
        ],
        "outbounds": [outbound],
    })


def convert_vmess_uri(uri: str, listen_port: int = 1080) -> Dict[str, Any]:
    """Convert a VMess share URI into a sing-box configuration."""

    return build_sing_box_config(parse_vmess_uri(uri), listen_port)


def convert_proxy_uri(uri: str, listen_port: int = 1080) -> Dict[str, Any]:
    """Convert one VMess or VLESS share URI into a sing-box configuration."""

    value = _extract_proxy_uri(uri)
    if value.startswith("vless://"):
        return build_vless_sing_box_config(parse_vless_uri(value), listen_port)
    return build_sing_box_config(parse_vmess_uri(value), listen_port)
