"""Child process and Kiro device-login lifecycle management."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import pty
import re
import secrets
import shutil
import signal
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

from loguru import logger

from gateway_control.cloudflare_tunnel import (
    CloudflareProvisioningError,
    CloudflareTunnelProvisioner,
)
from gateway_control.vmess import VmessConfigError, convert_proxy_uri

ANSI_PATTERN = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
CODE_PATTERN = re.compile(r"Code:\s*([A-Z0-9-]+)")
URL_PATTERN = re.compile(
    r"(?:Open this URL|Verification URL):\s*(https://\S+)",
    re.IGNORECASE,
)
SUCCESS_PATTERNS = (
    "Logged in successfully",
    "Login successful",
    "Successfully logged in",
)


@dataclass
class LoginState:
    """Public state for the active Kiro CLI login flow."""

    status: str = "idle"
    code: str = ""
    url: str = ""
    message: str = ""
    provider: str = "organization"
    previous_user: str = ""


class ProcessManager:
    """Manage the bundled services and the external Kiro CLI."""

    def __init__(self) -> None:
        """Initialize paths and process state from environment variables."""

        self.config_dir = Path(os.getenv("GATEWAY_CONFIG_DIR", "/config"))
        self.kiro_home = self.config_dir / "kiro-home"
        self.settings_path = self.config_dir / "gateway" / "settings.json"
        self.api_key_path = self.config_dir / "gateway" / "proxy-api-key.txt"
        self.vmess_path = self.config_dir / "proxy" / "vmess-uri.txt"
        self.tunnel_token_path = self.config_dir / "tunnel" / "cloudflared-token.txt"
        self.legacy_creds_path = self.config_dir / "kiro" / "kiro-auth-token.json"
        self.cli_db_path = self._cli_database_path(self.kiro_home)
        self.sing_box_config_path = self.config_dir / "runtime" / "sing-box.json"
        self.kiro_cli_binary = self._external_binary(
            "KIRO_CLI_BINARY",
            "kiro-cli",
        )
        self.cloudflared_binary = self._component_binary(
            "CLOUDFLARED_BINARY",
            "cloudflared",
        )
        self.sing_box_binary = self._component_binary(
            "SING_BOX_BINARY",
            "sing-box",
        )
        self.processes: Dict[str, asyncio.subprocess.Process] = {}
        self.login_process: Optional[asyncio.subprocess.Process] = None
        self.login_task: Optional[asyncio.Task[None]] = None
        self.login_state = LoginState()
        self.current_user = "Kiro Desktop 凭据" if self.legacy_creds_path.exists() else "尚未登录"
        self._lock = asyncio.Lock()

    def get_api_key(self) -> str:
        """Return the setup and gateway API key without logging it."""

        if self.api_key_path.exists():
            return self.api_key_path.read_text(encoding="utf-8").strip()
        return os.getenv("PROXY_API_KEY", "").strip()

    @staticmethod
    def requires_proxy() -> bool:
        """Return whether this deployment requires a VMess or VLESS egress."""

        return os.getenv("REQUIRE_VMESS", "true").lower() in {"true", "1", "yes"}

    def is_bootstrapped(self) -> bool:
        """Return whether first-run local-disk configuration is complete."""

        proxy_ready = not self.requires_proxy() or self.vmess_path.exists()
        return bool(self.get_api_key()) and proxy_ready

    def load_settings(self) -> Dict[str, str]:
        """Load non-secret login preferences from the mounted volume."""

        defaults = {
            "provider": "organization",
            "identity_provider": os.getenv("KIRO_IDENTITY_PROVIDER", "").strip(),
            "region": os.getenv("KIRO_REGION", "us-east-1").strip(),
        }
        if not self.settings_path.exists():
            return defaults
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return defaults
        return {
            "provider": str(raw.get("provider") or defaults["provider"]),
            "identity_provider": str(
                raw.get("identity_provider") or defaults["identity_provider"]
            ),
            "region": str(raw.get("region") or defaults["region"]),
        }

    def save_settings(self, settings: Dict[str, str]) -> None:
        """Persist non-secret login preferences with owner-only permissions."""

        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.settings_path.chmod(0o600)

    def status(self) -> Dict[str, object]:
        """Return a secret-free health snapshot for the setup page."""

        proxy_required = self.requires_proxy()
        vmess_ready = self.vmess_path.exists() and bool(
            self.vmess_path.read_text(encoding="utf-8").strip()
        )
        egress_ready = vmess_ready if proxy_required else True
        egress_running = self._running("sing-box") if proxy_required else True
        tunnel_ready = self.tunnel_token_path.exists() and bool(
            self.tunnel_token_path.read_text(encoding="utf-8").strip()
        )
        auth_ready = self.cli_db_path.exists() or self.legacy_creds_path.exists()
        return {
            "login": asdict(self.login_state),
            "settings": self.load_settings(),
            "current_user": self.current_user,
            "egress_mode": "proxy" if proxy_required else "direct",
            "components": {
                "kiro": {"ready": auth_ready, "running": self._running("gateway")},
                "gateway": {
                    "ready": auth_ready and egress_ready,
                    "running": self._running("gateway"),
                },
                "vmess": {
                    "ready": egress_ready,
                    "running": egress_running,
                    "mode": "proxy" if proxy_required else "direct",
                },
                "tunnel": {"ready": tunnel_ready, "running": self._running("cloudflared")},
            },
        }

    async def start(self) -> None:
        """Start configured infrastructure processes."""

        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.kiro_home.mkdir(parents=True, exist_ok=True)
        await self._start_sing_box()
        await self._start_gateway()
        await self._start_cloudflared()
        await self._refresh_current_user()

    async def stop(self) -> None:
        """Stop all managed child processes gracefully."""

        if self.login_process and self.login_process.returncode is None:
            self.login_process.send_signal(signal.SIGTERM)
        for process in self.processes.values():
            if process.returncode is None:
                process.send_signal(signal.SIGTERM)
        await asyncio.gather(
            *(process.wait() for process in self.processes.values()),
            return_exceptions=True,
        )
        self.processes.clear()

    async def start_login(
        self,
        provider: str,
        identity_provider: str,
        region: str,
    ) -> LoginState:
        """Start a non-interactive Kiro CLI device authorization flow."""

        async with self._lock:
            if self.login_process and self.login_process.returncode is None:
                raise RuntimeError("A Kiro login is already in progress")
            normalized_provider = provider.strip().lower()
            if normalized_provider not in {"organization", "builder"}:
                raise ValueError("Provider must be organization or builder")
            if normalized_provider == "organization" and not identity_provider.startswith("https://"):
                raise ValueError("Identity Center Start URL must begin with https://")
            if not re.fullmatch(r"[a-z]{2}(?:-gov)?-[a-z]+-\d", region.strip()):
                raise ValueError("AWS region format is invalid")

            settings = {
                "provider": normalized_provider,
                "identity_provider": identity_provider.strip(),
                "region": region.strip(),
            }
            self.save_settings(settings)
            self.login_state = LoginState(
                status="starting",
                provider=normalized_provider,
                previous_user=self.current_user,
            )
            self.login_task = asyncio.create_task(self._run_login(settings))
            return self.login_state

    async def bootstrap(self, vmess_uri: str = "") -> str:
        """Claim an unconfigured instance and initialize its local disk.

        Args:
            vmess_uri: Optional VMess or VLESS share URI for proxied deployments.

        Returns:
            The generated setup and gateway API key.

        Raises:
            RuntimeError: If the instance has already been configured.
            ValueError: If the supplied proxy value is invalid.
        """

        async with self._lock:
            if self.is_bootstrapped():
                raise RuntimeError("This gateway has already been configured")
            normalized_vmess = vmess_uri.strip()
            if self.requires_proxy():
                convert_proxy_uri(normalized_vmess)
            generated_key = f"kgw_{secrets.token_urlsafe(36)}"

            if self.requires_proxy():
                self._write_secret(self.vmess_path, normalized_vmess)
            self._write_secret(self.api_key_path, generated_key)

            if self.requires_proxy():
                await self._start_sing_box()
            return generated_key

    async def authorize_cloudflare(self) -> None:
        """Provision through the SDK and activate the Cloudflare connector.

        Raises:
            RuntimeError: If neither SDK nor deployment token configuration is available.
        """

        async with self._lock:
            sdk_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
            if sdk_token:
                try:
                    result = await asyncio.to_thread(
                        CloudflareTunnelProvisioner.from_env().provision
                    )
                except CloudflareProvisioningError as exc:
                    logger.warning(
                        "Cloudflare SDK provisioning failed: {}",
                        type(exc).__name__,
                    )
                    raise RuntimeError(
                        "Cloudflare SDK could not provision the Tunnel; check the API "
                        "token, account, zone, and Tunnel settings"
                    ) from exc
                self._write_secret(self.tunnel_token_path, result.token)
            elif not self.tunnel_token_path.exists():
                tunnel_token = os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
                if len(tunnel_token) < 32:
                    raise RuntimeError(
                        "Cloudflare SDK is not configured; set CLOUDFLARE_API_TOKEN "
                        "or provide a pre-provisioned CLOUDFLARE_TUNNEL_TOKEN"
                    )
                self._write_secret(self.tunnel_token_path, tunnel_token)
            await self._start_cloudflared()

    @staticmethod
    def _write_secret(path: Path, value: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(f"{value}\n", encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)

    @staticmethod
    def _cli_database_path(kiro_home: Path) -> Path:
        """Resolve the Kiro CLI database for the active operating system.

        Args:
            kiro_home: Private HOME directory assigned to the managed Kiro CLI.

        Returns:
            An explicit override when configured, otherwise the platform-native
            Kiro CLI data path.
        """

        configured_path = os.getenv("KIRO_CLI_DB_FILE", "").strip()
        if configured_path:
            return Path(configured_path).expanduser()
        if sys.platform == "darwin":
            return (
                kiro_home
                / "Library"
                / "Application Support"
                / "kiro-cli"
                / "data.sqlite3"
            )
        return kiro_home / ".local" / "share" / "kiro-cli" / "data.sqlite3"

    @staticmethod
    def _device_verification_url(settings: Dict[str, str]) -> str:
        """Return the AWS device page when Kiro CLI only prints a code."""

        if settings.get("provider") != "organization":
            return ""
        region = settings.get("region", "").strip()
        if not re.fullmatch(r"[a-z]{2}(?:-gov)?-[a-z]+-\d", region):
            return ""
        return f"https://device.sso.{region}.amazonaws.com/"

    def _update_login_state_from_output(
        self,
        output: str,
        settings: Dict[str, str],
    ) -> None:
        """Extract device authorization state from Kiro CLI terminal output."""

        code_match = CODE_PATTERN.search(output)
        url_match = URL_PATTERN.search(output)
        if code_match:
            self.login_state.code = code_match.group(1)
            if not self.login_state.url:
                self.login_state.url = self._device_verification_url(settings)
        if url_match:
            self.login_state.url = url_match.group(1)
        if any(pattern in output for pattern in SUCCESS_PATTERNS):
            self.login_state.status = "success"

    async def _run_login(self, settings: Dict[str, str]) -> None:
        command = [self.kiro_cli_binary, "login", "--use-device-flow"]
        if settings["provider"] == "organization":
            command.extend(
                [
                    "--license",
                    "pro",
                    "--identity-provider",
                    settings["identity_provider"],
                    "--region",
                    settings["region"],
                ]
            )
        else:
            command.extend(["--license", "free"])

        env = self._proxy_environment()
        env["HOME"] = str(self.kiro_home)
        env["TERM"] = "dumb"
        backup_dir = self.config_dir / "runtime" / "login-backup"
        master_fd: Optional[int] = None
        try:
            await self._stop_gateway()
            self._backup_cli_state(backup_dir)
            await self._logout_cli(env)
            master_fd, slave_fd = pty.openpty()
            self.login_process = await asyncio.create_subprocess_exec(
                *command,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                start_new_session=True,
            )
            os.close(slave_fd)
            self.login_state.status = "waiting"
            buffer = ""
            accepted_start_url = False
            accepted_region = False
            while True:
                try:
                    chunk = await asyncio.to_thread(os.read, master_fd, 1024)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                buffer = (
                    buffer
                    + ANSI_PATTERN.sub("", chunk.decode("utf-8", errors="replace"))
                )[-8192:]
                if "Enter Start URL" in buffer and not accepted_start_url:
                    os.write(master_fd, b"\r")
                    accepted_start_url = True
                if "Enter Region" in buffer and not accepted_region:
                    os.write(master_fd, b"\r")
                    accepted_region = True
                self._update_login_state_from_output(buffer, settings)

            return_code = await self.login_process.wait()
            if return_code == 0:
                self.login_state.status = "success"
                self.login_state.message = "新账号已接管 Gateway"
                self._clear_backup(backup_dir)
                await self._refresh_current_user()
                await self._restart_gateway()
            else:
                self._restore_cli_state(backup_dir)
                self.login_state.status = "error"
                self.login_state.message = "切换失败，已恢复原账号"
                await self._restart_gateway()
        except FileNotFoundError:
            self._restore_cli_state(backup_dir)
            self.login_state.status = "error"
            self.login_state.message = (
                "未找到 kiro-cli；请安装 Kiro CLI 或设置 KIRO_CLI_BINARY"
            )
        except OSError as exc:
            logger.warning("Unable to launch Kiro CLI: {}", type(exc).__name__)
            self._restore_cli_state(backup_dir)
            self.login_state.status = "error"
            self.login_state.message = "无法启动 Kiro CLI，已恢复原账号"
            await self._restart_gateway()
        finally:
            if master_fd is not None:
                try:
                    os.close(master_fd)
                except OSError:
                    pass
            self.login_process = None

    async def _start_sing_box(self) -> None:
        if not self.requires_proxy():
            logger.info("Direct egress enabled; sing-box is not required")
            return
        if not self.vmess_path.exists():
            logger.warning("Proxy URI not configured; outbound Kiro access remains disabled")
            return
        try:
            config = convert_proxy_uri(self.vmess_path.read_text(encoding="utf-8"))
        except (OSError, VmessConfigError) as exc:
            logger.warning("Proxy configuration is invalid: {}", str(exc))
            return
        self.sing_box_config_path.parent.mkdir(parents=True, exist_ok=True)
        self.sing_box_config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.sing_box_config_path.chmod(0o600)
        await self._spawn(
            "sing-box",
            [
                self.sing_box_binary,
                "run",
                "-c",
                str(self.sing_box_config_path),
            ],
        )

    async def _start_gateway(self) -> None:
        if self.requires_proxy() and not self._running("sing-box"):
            logger.warning("Kiro Gateway is held until a valid proxy route is configured")
            return
        if not (self.cli_db_path.exists() or self.legacy_creds_path.exists()):
            logger.warning("Kiro Gateway is held until Kiro login completes")
            return

        env = self._proxy_environment()
        env.update(
            {
                "SERVER_HOST": "127.0.0.1",
                "SERVER_PORT": os.getenv("INTERNAL_GATEWAY_PORT", "29000"),
                "PROXY_API_KEY": self.get_api_key(),
                "PROFILE_ARN": os.getenv("PROFILE_ARN", ""),
                "KIRO_REGION": os.getenv("KIRO_REGION", "us-east-1"),
                "KIRO_API_REGION": os.getenv("KIRO_API_REGION", "us-east-1"),
            }
        )
        if self.requires_proxy():
            env["VPN_PROXY_URL"] = "http://127.0.0.1:1080"
        else:
            env.pop("VPN_PROXY_URL", None)
        if self.cli_db_path.exists():
            env["KIRO_CLI_DB_FILE"] = str(self.cli_db_path)
            env.pop("KIRO_CREDS_FILE", None)
        else:
            env["KIRO_CREDS_FILE"] = str(self.legacy_creds_path)
            env.pop("KIRO_CLI_DB_FILE", None)
        await self._spawn("gateway", self._gateway_command(), env=env)

    async def _start_cloudflared(self) -> None:
        if not self.is_bootstrapped():
            logger.warning("Cloudflare Tunnel is held until local bootstrap completes")
            return
        if not self.tunnel_token_path.exists():
            logger.warning("Cloudflare Tunnel token not configured")
            return
        command = [
            self.cloudflared_binary,
            "tunnel",
            "run",
            "--token-file",
            str(self.tunnel_token_path),
        ]
        if not os.getenv("CLOUDFLARE_API_TOKEN", "").strip():
            command.extend(
                [
                    "--url",
                    os.getenv(
                        "CLOUDFLARE_ORIGIN_URL",
                        "http://127.0.0.1:18080",
                    ),
                ]
            )
        await self._spawn(
            "cloudflared",
            command,
        )

    async def _restart_gateway(self) -> None:
        await self._stop_gateway()
        await self._start_gateway()

    async def _stop_gateway(self) -> None:
        process = self.processes.get("gateway")
        if process and process.returncode is None:
            process.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        self.processes.pop("gateway", None)

    async def _logout_cli(self, env: Dict[str, str]) -> None:
        if not self.cli_db_path.exists():
            return
        process = await asyncio.create_subprocess_exec(
            self.kiro_cli_binary,
            "logout",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
        await process.wait()

    async def _refresh_current_user(self) -> None:
        if not self.cli_db_path.exists():
            if self.legacy_creds_path.exists():
                self.current_user = "Kiro Desktop 凭据"
            else:
                self.current_user = "尚未登录"
            return
        env = self._proxy_environment()
        env["HOME"] = str(self.kiro_home)
        try:
            process = await asyncio.create_subprocess_exec(
                self.kiro_cli_binary,
                "whoami",
                "--format",
                "json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=15)
        except (FileNotFoundError, OSError, asyncio.TimeoutError):
            self.current_user = "Kiro CLI 账号"
            return
        if process.returncode != 0:
            self.current_user = "Kiro CLI 账号"
            return
        try:
            profile = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.current_user = "Kiro CLI 账号"
            return
        self.current_user = self._identity_label(profile)

    @staticmethod
    def _identity_label(value: object) -> str:
        if isinstance(value, dict):
            preferred_keys = ("email", "userName", "username", "displayName", "name")
            for key in preferred_keys:
                candidate = value.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
            for candidate in value.values():
                result = ProcessManager._identity_label(candidate)
                if result != "Kiro CLI 账号":
                    return result
        elif isinstance(value, list):
            for candidate in value:
                result = ProcessManager._identity_label(candidate)
                if result != "Kiro CLI 账号":
                    return result
        return "Kiro CLI 账号"

    def _backup_cli_state(self, backup_dir: Path) -> None:
        self._clear_backup(backup_dir)
        if not self.cli_db_path.parent.exists():
            return
        backup_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            source = Path(f"{self.cli_db_path}{suffix}")
            if source.exists():
                shutil.copy2(source, backup_dir / source.name)

    def _restore_cli_state(self, backup_dir: Path) -> None:
        if not backup_dir.exists():
            return
        self.cli_db_path.parent.mkdir(parents=True, exist_ok=True)
        for source in backup_dir.iterdir():
            if source.is_file():
                shutil.copy2(source, self.cli_db_path.parent / source.name)
        self._clear_backup(backup_dir)

    @staticmethod
    def _clear_backup(backup_dir: Path) -> None:
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

    async def _spawn(
        self,
        name: str,
        command: list[str],
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        if self._running(name):
            logger.info("{} is already running", name)
            return
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=None,
                stderr=None,
                env=env or os.environ.copy(),
            )
        except FileNotFoundError:
            logger.error("{} binary is missing from the image", name)
            return
        self.processes[name] = process
        logger.info("{} started", name)

    def _proxy_environment(self) -> Dict[str, str]:
        env = os.environ.copy()
        if self._running("sing-box"):
            env.update(
                {
                    "HTTP_PROXY": "http://127.0.0.1:1080",
                    "HTTPS_PROXY": "http://127.0.0.1:1080",
                    "ALL_PROXY": "socks5://127.0.0.1:1080",
                    "NO_PROXY": "127.0.0.1,localhost",
                }
            )
        return env

    def _running(self, name: str) -> bool:
        process = self.processes.get(name)
        return process is not None and process.returncode is None

    @staticmethod
    def _external_binary(environment_name: str, binary_name: str) -> str:
        """Resolve a user-installed binary without requiring a shell.

        Args:
            environment_name: Optional environment variable containing an explicit path.
            binary_name: Executable filename to locate.

        Returns:
            An explicit path when found, otherwise the filename for an actionable
            ``FileNotFoundError`` at launch time.
        """

        configured = os.getenv(environment_name, "").strip()
        if configured:
            return configured
        discovered = shutil.which(binary_name)
        if discovered:
            return discovered
        for directory in (
            Path.home() / ".local" / "bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ):
            candidate = directory / binary_name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        return binary_name

    @classmethod
    def _component_binary(cls, environment_name: str, binary_name: str) -> str:
        """Resolve a connector bundled by PyInstaller or supplied by a container.

        Args:
            environment_name: Optional environment variable containing an explicit path.
            binary_name: Executable filename to locate.

        Returns:
            Path to the packaged or system component.
        """

        configured = os.getenv(environment_name, "").strip()
        if configured:
            return configured
        bundle_root = getattr(sys, "_MEIPASS", "")
        if bundle_root:
            bundled = Path(bundle_root) / "bin" / binary_name
            if bundled.is_file():
                return str(bundled)
        return cls._external_binary(environment_name, binary_name)

    @staticmethod
    def _gateway_command() -> list[str]:
        """Return a child command that needs no external Python executable.

        Returns:
            The current frozen executable in internal-server mode, or the active
            interpreter and source entry point during development.
        """

        if getattr(sys, "frozen", False):
            return [sys.executable, "--internal-gateway"]
        source_entrypoint = Path(__file__).resolve().parents[1] / "main.py"
        return [sys.executable, str(source_entrypoint)]

    def is_running(self, name: str) -> bool:
        """Return whether a named managed process is alive."""

        return self._running(name)


manager = ProcessManager()
