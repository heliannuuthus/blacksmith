from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _supports_cartoon_runtime(python: Path) -> bool:
    try:
        completed = subprocess.run(
            [
                str(python),
                "-c",
                "import importlib.util;"
                "raise SystemExit(0 if "
                "importlib.util.find_spec('torch') and "
                "importlib.util.find_spec('torchvision') else 1)",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def _runtime_python() -> Path | None:
    root = _project_root()
    configured = os.environ.get("BEADLOOM_CARTOON_PYTHON")
    candidates = [
        Path(configured).expanduser() if configured else None,
        root / "models/beadloom-cartoon-worker/.venv/bin/python",
        root / "models/fluxtext-worker/.venv/bin/python",
        Path(sys.executable),
    ]
    for candidate in candidates:
        if (
            candidate is not None
            and candidate.is_file()
            and os.access(candidate, os.X_OK)
            and _supports_cartoon_runtime(candidate)
        ):
            return candidate
    return None


def _model_repository() -> Path:
    configured = os.environ.get("BEADLOOM_CARTOON_MODEL_DIR")
    if configured:
        return Path(configured).expanduser()
    return _project_root() / "models/beadloom-cartoon-worker/animegan2-pytorch"


def cartoonization_available() -> bool:
    repository = _model_repository()
    return (
        _runtime_python() is not None
        and (repository / "model.py").is_file()
        and (repository / "weights/face_paint_512_v2.pt").is_file()
    )


def cartoonize_portrait(image: Image.Image) -> Image.Image:
    """Apply the local AnimeGANv2 portrait model while preserving transparency."""
    if not cartoonization_available():
        raise RuntimeError(
            "未找到本地 AnimeGANv2 运行时。请按 Beadloom README 的“卡通化”章节安装模型。"
        )

    repository = _model_repository()
    runtime = _runtime_python()
    if runtime is None:
        raise RuntimeError("未找到包含 PyTorch 与 torchvision 的卡通化运行环境。")
    worker = Path(__file__).with_name("cartoon_worker.py")
    with tempfile.TemporaryDirectory(prefix="beadloom-cartoon-") as directory:
        input_path = Path(directory) / "input.png"
        output_path = Path(directory) / "output.png"
        image.save(input_path)
        completed = subprocess.run(
            [
                str(runtime),
                str(worker),
                str(input_path),
                str(output_path),
                "--repository",
                str(repository),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip().splitlines()
            message = detail[-1] if detail else "本地模型进程异常退出"
            raise RuntimeError(message)
        with Image.open(output_path) as result:
            return result.convert("RGBA" if "A" in result.getbands() else "RGB").copy()
