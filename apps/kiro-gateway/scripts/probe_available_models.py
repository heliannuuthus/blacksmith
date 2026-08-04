"""Probe Kiro model discovery endpoints without printing credentials."""

from __future__ import annotations

import asyncio
import os

import httpx

from kiro.auth import KiroAuthManager
from kiro.utils import get_kiro_headers


SQLITE_DB = os.getenv(
    "KIRO_CLI_DB_FILE",
    "/config/kiro-home/.local/share/kiro-cli/data.sqlite3",
)
PROFILE_ARN = os.getenv("PROFILE_ARN", "").strip()
SSO_REGION = os.getenv("KIRO_REGION", "us-east-1").strip()
API_REGION = os.getenv("KIRO_API_REGION", "us-east-1").strip()
PROXY_URL = os.getenv("VPN_PROXY_URL", "http://127.0.0.1:1080").strip() or None


async def main() -> None:
    """Probe configured Kiro model endpoints without exposing credentials."""

    auth = KiroAuthManager(
        sqlite_db=SQLITE_DB,
        profile_arn=PROFILE_ARN,
        region=SSO_REGION,
        api_region=API_REGION,
    )
    token = await auth.get_access_token()
    headers = get_kiro_headers(auth, token)
    q_url = f"https://q.{API_REGION}.amazonaws.com/ListAvailableModels"
    runtime_url = f"https://runtime.{API_REGION}.kiro.dev/ListAvailableModels"
    probes = [
        (
            "q-without-profile",
            q_url,
            {"origin": "AI_EDITOR"},
        ),
        (
            "runtime",
            runtime_url,
            {"origin": "AI_EDITOR"},
        ),
    ]
    if PROFILE_ARN:
        probes.insert(
            0,
            (
                "q-with-profile",
                q_url,
                {"origin": "AI_EDITOR", "profileArn": PROFILE_ARN},
            ),
        )

    async with httpx.AsyncClient(
        proxy=PROXY_URL,
        timeout=30,
        follow_redirects=True,
    ) as client:
        for label, url, params in probes:
            response = await client.get(url, headers=headers, params=params)
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            model_ids = [
                str(model.get("modelId"))
                for model in payload.get("models", [])
                if model.get("modelId")
            ]
            error = (
                payload.get("message")
                or (payload.get("error") or {}).get("message")
                or ""
            )
            print(
                {
                    "probe": label,
                    "status": response.status_code,
                    "models": model_ids,
                    "error": str(error)[:240],
                }
            )


if __name__ == "__main__":
    asyncio.run(main())
