"""Client-side FLUX-Text editing logic for RasterRecast's private AI worker."""

from __future__ import annotations

import io
import tempfile
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFilter

from raster_recast.core import Box, validate_box
from raster_recast.inference_worker import AUTH_KEY

AI_MODEL_DOWNLOAD_GB = 19.4
AI_DISK_RESERVE_GB = 30
DEFAULT_TIMEOUT_SECONDS = 30 * 60
DEFAULT_SOCKET_PATH = Path(tempfile.gettempdir()) / "raster-recast.sock"
DEFAULT_INFERENCE_PROFILE = "fast"

ProgressCallback = Callable[[str], None]


class AIBackendUnavailable(RuntimeError):
    """Raised when the private FLUX-Text process cannot serve a request."""


class AIBackendCancelled(RuntimeError):
    """Raised when an active FLUX-Text request is cooperatively cancelled."""


@dataclass(frozen=True)
class AIModelProfile:
    label: str
    description: str


@dataclass(frozen=True)
class InferenceProfile:
    key: str
    label: str
    steps: int
    description: str


MODEL_PROFILE = AIModelProfile(
    label="FLUX-Text · Multi-Resolution",
    description="纯 AI 场景文字编辑｜中文笔画约束、字体风格迁移、局部背景重建",
)

INFERENCE_PROFILES = (
    InferenceProfile("fast", "快速", 20, "减少约 29% 扩散步骤，适合日常预览"),
    InferenceProfile("quality", "质量", 28, "完整扩散步骤，适合复杂字体和最终导出"),
)
INFERENCE_PROFILE_BY_KEY = {profile.key: profile for profile in INFERENCE_PROFILES}


def get_inference_profile(key: str) -> InferenceProfile:
    """Resolve a stable user-facing inference profile key."""
    try:
        return INFERENCE_PROFILE_BY_KEY[key]
    except KeyError as exc:
        raise ValueError(f"未知性能档位：{key}") from exc


def _connect(socket_path: Path):  # type: ignore[no-untyped-def]
    try:
        return Client(str(socket_path), family="AF_UNIX", authkey=AUTH_KEY)
    except (OSError, EOFError) as exc:
        raise AIBackendUnavailable(f"无法连接内置 FLUX-Text 引擎：{exc}") from exc


def ai_environment_status(socket_path: Path | None = None) -> tuple[bool, str]:
    """Check the private standalone worker without loading model weights."""
    path = socket_path or DEFAULT_SOCKET_PATH
    try:
        connection = _connect(path)
        try:
            connection.send({"operation": "health"})
            if not connection.poll(2):
                return False, "内置 FLUX-Text 引擎尚未响应"
            response = connection.recv()
        finally:
            connection.close()
    except (AIBackendUnavailable, EOFError, OSError):
        return False, "内置 FLUX-Text 引擎尚未启动"
    if response.get("type") != "ready":
        return False, "内置 FLUX-Text 引擎状态异常"
    return True, "FLUX-Text AI 引擎已就绪"


def build_edit_prompt(replacement: str) -> str:
    """Build the semantic condition used alongside FLUX-Text glyph guidance."""
    text = replacement.strip()
    if not text:
        raise ValueError("FLUX-Text 精确替换需要填写新文字")
    return (
        "A faithful reconstruction of the original image, preserving its typography, "
        "stroke weight, colors, spacing, perspective, lighting, material and background, "
        f'that reads exactly "{text}".'
    )


def expand_box(image: Image.Image, box: Box, context: int) -> Box:
    """Expand a selection by context pixels while staying inside the image."""
    x, y, width, height = validate_box(image, box)
    context = max(0, context)
    left = max(0, x - context)
    top = max(0, y - context)
    right = min(image.width, x + width + context)
    bottom = min(image.height, y + height + context)
    return left, top, right - left, bottom - top


def prepare_fluxtext_input(
    image: Image.Image,
    expanded: Box,
    selection: Box,
) -> Image.Image:
    """Create an RGBA contextual crop whose transparent pixels are the edit mask."""
    ex, ey, expanded_width, expanded_height = expanded
    x, y, width, height = validate_box(image, selection)
    crop = image.convert("RGBA").crop((ex, ey, ex + expanded_width, ey + expanded_height))
    alpha = Image.new("L", crop.size, 255)
    draw = ImageDraw.Draw(alpha)
    left = x - ex
    top = y - ey
    draw.rectangle((left, top, left + width - 1, top + height - 1), fill=0)
    crop.putalpha(alpha)
    return crop


def merge_generated_selection(
    original: Image.Image,
    generated_crop: Image.Image,
    expanded: Box,
    selection: Box,
    *,
    blend_margin: int | None = None,
    feather: int = 4,
) -> Image.Image:
    """Merge the selection plus a soft safety edge for generated strokes."""
    ex, ey, expanded_width, expanded_height = expanded
    x, y, width, height = validate_box(original, selection)
    resized = generated_crop.convert("RGB").resize(
        (expanded_width, expanded_height), Image.Resampling.LANCZOS
    )

    if blend_margin is None:
        blend_margin = max(8, round(min(width, height) * 0.3))
    blend_margin = max(0, blend_margin)
    feather = max(0, feather)

    blend_left = max(ex, x - blend_margin)
    blend_top = max(ey, y - blend_margin)
    blend_right = min(ex + expanded_width, x + width + blend_margin)
    blend_bottom = min(ey + expanded_height, y + height + blend_margin)
    relative = (
        blend_left - ex,
        blend_top - ey,
        blend_right - ex,
        blend_bottom - ey,
    )
    patch = resized.crop(relative)

    base = original.convert("RGBA")
    patch_rgba = patch.convert("RGBA")
    patch_width, patch_height = patch.size
    mask = Image.new("L", patch.size, 0)
    mask_draw = ImageDraw.Draw(mask)
    solid_margin = max(0, blend_margin - feather * 2)
    selection_left = x - blend_left
    selection_top = y - blend_top
    selection_right = selection_left + width
    selection_bottom = selection_top + height
    mask_draw.rectangle(
        (
            max(0, selection_left - solid_margin),
            max(0, selection_top - solid_margin),
            min(patch_width - 1, selection_right - 1 + solid_margin),
            min(patch_height - 1, selection_bottom - 1 + solid_margin),
        ),
        fill=255,
    )
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    base.paste(patch_rgba, (blend_left, blend_top), mask)
    return base if original.mode == "RGBA" else base.convert("RGB")


class FluxTextBackend:
    """Client for the standalone, local FLUX-Text/MMGP process."""

    def __init__(self, socket_path: Path | None = None) -> None:
        self.socket_path = socket_path or DEFAULT_SOCKET_PATH
        self._connection_lock = threading.Lock()
        self._active_connection: Connection | None = None
        self._cancel_sent = False

    def cancel_current(self) -> bool:
        """Ask the worker to stop after its current diffusion step."""
        with self._connection_lock:
            connection = self._active_connection
            if connection is None:
                return False
            if self._cancel_sent:
                return True
            try:
                connection.send({"operation": "cancel"})
            except (BrokenPipeError, EOFError, OSError):
                return False
            self._cancel_sent = True
            return True

    def _generate(
        self,
        image: Image.Image,
        replacement: str,
        *,
        steps: int,
        seed: int,
        progress: ProgressCallback,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> Image.Image:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        connection = _connect(self.socket_path)
        try:
            connection.send(
                {
                    "operation": "edit",
                    "image": buffer.getvalue(),
                    "replacement": replacement.strip(),
                    "prompt": build_edit_prompt(replacement),
                    "steps": steps,
                    "seed": seed,
                }
            )
            with self._connection_lock:
                self._active_connection = connection
                self._cancel_sent = False
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if not connection.poll(min(1.0, deadline - time.monotonic())):
                    continue
                response = connection.recv()
                response_type = response.get("type")
                if response_type == "progress":
                    progress(str(response.get("message", "AI 正在处理…")))
                elif response_type == "error":
                    raise AIBackendUnavailable(
                        f"FLUX-Text 推理失败：{response.get('message', '未知错误')}"
                    )
                elif response_type == "cancelled":
                    raise AIBackendCancelled("FLUX-Text 推理已取消")
                elif response_type == "result":
                    with Image.open(io.BytesIO(response["image"])) as result:
                        return result.convert("RGB")
                else:
                    raise AIBackendUnavailable(f"AI 引擎返回了未知消息：{response_type}")
        except (EOFError, OSError) as exc:
            raise AIBackendUnavailable(f"内置 FLUX-Text 引擎意外退出：{exc}") from exc
        finally:
            with self._connection_lock:
                if self._active_connection is connection:
                    self._active_connection = None
                    self._cancel_sent = False
            connection.close()
        raise AIBackendUnavailable("FLUX-Text 推理超时")

    def edit_region(
        self,
        image: Image.Image,
        box: Box,
        replacement: str,
        *,
        context: int = 96,
        profile: str = DEFAULT_INFERENCE_PROFILE,
        seed: int = 1,
        progress: ProgressCallback | None = None,
    ) -> Image.Image:
        """Send one contextual region to the private worker and merge its AI result."""
        report = progress or (lambda _message: None)
        build_edit_prompt(replacement)
        available, reason = ai_environment_status(self.socket_path)
        if not available:
            raise AIBackendUnavailable(reason)

        inference_profile = get_inference_profile(profile)
        expanded = expand_box(image, box, context)
        model_input = prepare_fluxtext_input(image, expanded, box)
        report(f"正在执行{inference_profile.label}档 {inference_profile.steps} 步纯 AI 文字编辑…")
        generated = self._generate(
            model_input,
            replacement,
            steps=inference_profile.steps,
            seed=seed,
            progress=report,
        )
        report("正在将 AI 局部结果合回原图…")
        return merge_generated_selection(image, generated, expanded, box)
