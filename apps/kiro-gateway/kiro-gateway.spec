"""PyInstaller definition for the dependency-free Kiro Gateway executable."""

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules


project_dir = Path(SPEC).resolve().parent
connector = os.environ.get("CLOUDFLARED_BUILD_BINARY", "").strip()
if not connector:
    raise RuntimeError("CLOUDFLARED_BUILD_BINARY must point to the connector to embed")

cloudflare_data, cloudflare_binaries, cloudflare_hidden = collect_all("cloudflare")
tiktoken_data, tiktoken_binaries, tiktoken_hidden = collect_all("tiktoken")

analysis = Analysis(
    [str(project_dir / "gateway_control" / "entrypoint.py")],
    pathex=[str(project_dir)],
    binaries=[
        *cloudflare_binaries,
        *tiktoken_binaries,
        (connector, "bin"),
    ],
    datas=[
        *cloudflare_data,
        *tiktoken_data,
        (
            str(project_dir / "gateway_control" / "static"),
            "gateway_control/static",
        ),
    ],
    hiddenimports=[
        "gateway_control.app",
        "main",
        *cloudflare_hidden,
        *tiktoken_hidden,
        *collect_submodules("uvicorn"),
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="kiro-gateway",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
