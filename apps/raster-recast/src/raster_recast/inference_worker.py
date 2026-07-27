"""Standalone FLUX-Text/MMGP inference worker with local Unix-socket IPC."""
# mypy: disable-error-code="import-not-found,import-untyped"

from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import os
import sys
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection, Listener
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

AUTH_KEY = b"RasterRecast-FLUX-Text"
DEFAULT_TRANSFORMER = "flux1_fill_dev_transformer_mmgp.safetensors"
DEFAULT_TEXT_ENCODER = "flux1_fill_dev_text_encoder_2_mmgp.safetensors"
DEFAULT_LORA = "flux-text-multisize.safetensors"
DEFAULT_CPU_THREADS = 4
DEFAULT_PROCESS_NICE = 5
MIN_TRANSFORMER_BUDGET_MB = 1200
MAX_TRANSFORMER_BUDGET_MB = 6144


class InferenceCancelled(RuntimeError):
    """Raised inside the diffusion callback after a client cancellation."""


def recommended_transformer_budget(total_vram_mb: int, free_vram_mb: int) -> int:
    """Choose a conservative GPU-resident transformer budget in MiB."""
    available = min(total_vram_mb - 4608, free_vram_mb - 3584)
    clamped = max(MIN_TRANSFORMER_BUDGET_MB, min(MAX_TRANSFORMER_BUDGET_MB, available))
    return max(MIN_TRANSFORMER_BUDGET_MB, (clamped // 256) * 256)


def configured_transformer_budget(total_vram_mb: int, free_vram_mb: int) -> int:
    """Resolve an optional explicit budget or use the hardware recommendation."""
    configured = os.environ.get("RASTER_RECAST_VRAM_BUDGET_MB")
    if configured is None:
        return recommended_transformer_budget(total_vram_mb, free_vram_mb)
    try:
        budget = int(configured)
    except ValueError as exc:
        raise ValueError("RASTER_RECAST_VRAM_BUDGET_MB 必须是整数") from exc
    if not MIN_TRANSFORMER_BUDGET_MB <= budget <= MAX_TRANSFORMER_BUDGET_MB:
        raise ValueError(
            "RASTER_RECAST_VRAM_BUDGET_MB 必须介于 "
            f"{MIN_TRANSFORMER_BUDGET_MB} 和 {MAX_TRANSFORMER_BUDGET_MB} 之间"
        )
    return budget


def configure_process_resources() -> int:
    """Keep the inference worker responsive to the rest of the desktop."""
    configured = os.environ.get("RASTER_RECAST_CPU_THREADS", str(DEFAULT_CPU_THREADS))
    try:
        requested_threads = max(1, int(configured))
    except ValueError as exc:
        raise ValueError("RASTER_RECAST_CPU_THREADS 必须是正整数") from exc
    threads = min(requested_threads, os.cpu_count() or requested_threads)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(threads)
    try:
        os.nice(int(os.environ.get("RASTER_RECAST_PROCESS_NICE", DEFAULT_PROCESS_NICE)))
    except (AttributeError, OSError, ValueError):
        pass
    return threads


def _cancel_requested(connection: Connection) -> bool:
    if not connection.poll():
        return False
    message = connection.recv()
    if message.get("operation") != "cancel":
        raise ValueError(f"推理期间收到未知操作：{message.get('operation')}")
    return True


class FluxTextEngine:
    """Long-lived, directly loaded FLUX-Text pipeline using MMGP offload."""

    def __init__(self, runtime_root: Path, cpu_threads: int) -> None:
        self.runtime_root = runtime_root
        self.models = runtime_root / "models"
        self.source = runtime_root / "fluxtext-runtime"
        self.cpu_threads = cpu_threads
        self.transformer_budget_mb: int | None = None
        self.pipe: Any | None = None
        self._utils: Any | None = None
        self._condition_class: Any | None = None
        self._generate_fill: Any | None = None

    def _path(self, category: str, environment_name: str, default: str) -> Path:
        path = self.models / category / os.environ.get(environment_name, default)
        if not path.is_file():
            raise FileNotFoundError(f"缺少模型文件：{path}")
        return path

    def load(self) -> None:
        """Load and retain the quantized pipeline without importing ComfyUI."""
        if self.pipe is not None:
            return

        sys.path.insert(0, str(self.source))
        utils_spec = importlib.util.spec_from_file_location(
            "raster_recast_fluxtext_utils", self.source / "utils.py"
        )
        if utils_spec is None or utils_spec.loader is None:
            raise RuntimeError("无法加载 FLUX-Text 字形模块")
        utils = importlib.util.module_from_spec(utils_spec)
        utils_spec.loader.exec_module(utils)

        import torch
        import yaml
        from diffusers import FluxFillPipeline, FluxTransformer2DModel
        from flux_text.condition import Condition
        from flux_text.generate_fill import generate_fill
        from mmgp import offload
        from mmgp.offload import fast_load_transformers_model, profile_type
        from peft import LoraConfig
        from safetensors.torch import load_file
        from transformers import T5EncoderModel

        if not torch.cuda.is_available():
            raise RuntimeError("FLUX-Text 需要可用的 NVIDIA CUDA 显卡")
        torch.set_num_threads(self.cpu_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        transformer_path = self._path(
            "diffusion_models", "RASTER_RECAST_FLUX_TRANSFORMER", DEFAULT_TRANSFORMER
        )
        text_encoder_path = self._path(
            "text_encoders", "RASTER_RECAST_FLUX_TEXT_ENCODER", DEFAULT_TEXT_ENCODER
        )
        lora_path = self._path("loras", "RASTER_RECAST_FLUX_TEXT_LORA", DEFAULT_LORA)
        base_path = self.models / "AIFSH" / "flux1-fill-dev-mmgp"
        if not (base_path / "model_index.json").is_file():
            raise FileNotFoundError(f"缺少 FLUX.1 Fill 基础组件：{base_path}")

        transformer = fast_load_transformers_model(
            model_path=str(transformer_path),
            modelClass=FluxTransformer2DModel,
            do_quantize=True,
            forcedConfigPath=str(self.source / "configs" / "transformer_config.json"),
        )
        text_encoder_2 = fast_load_transformers_model(
            model_path=str(text_encoder_path),
            modelClass=T5EncoderModel,
            forcedConfigPath=str(self.source / "configs" / "text_encoder_2.json"),
        )
        pipe = FluxFillPipeline.from_pretrained(
            str(base_path),
            transformer=transformer,
            text_encoder_2=text_encoder_2,
            torch_dtype=torch.bfloat16,
        )
        pipe.vae_scale_factor = 8
        pipe.text_encoder.requires_grad_(False).eval()
        pipe.text_encoder_2.requires_grad_(False).eval()
        pipe.vae.requires_grad_(False).eval()

        with (self.source / "config.yaml").open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        pipe.transformer.add_adapter(LoraConfig(**config["train"]["lora_config"]))
        state_dict = load_file(str(lora_path))
        normalized = {
            key.replace("lora_A", "lora_A.default")
            .replace("lora_B", "lora_B.default")
            .replace("transformer.", ""): value
            for key, value in state_dict.items()
        }
        pipe.transformer.load_state_dict(normalized, strict=False)
        del state_dict, normalized
        free_vram, total_vram = torch.cuda.mem_get_info()
        self.transformer_budget_mb = configured_transformer_budget(
            total_vram // (1024 * 1024),
            free_vram // (1024 * 1024),
        )
        offload.profile(
            pipe,
            profile_type.LowRAM_LowVRAM,
            budgets={"transformer": self.transformer_budget_mb, "*": 3000},
        )

        self.pipe = pipe
        self._utils = utils
        self._condition_class = Condition
        self._generate_fill = generate_fill

    def edit(
        self,
        image_bytes: bytes,
        replacement: str,
        prompt: str,
        steps: int,
        seed: int,
        cancel_check: Callable[[], bool] | None = None,
    ) -> bytes:
        """Generate a contextual replacement crop and encode it as PNG."""
        self.load()
        assert self.pipe is not None
        assert self._utils is not None
        assert self._condition_class is not None
        assert self._generate_fill is not None

        import numpy as np
        import torch

        if cancel_check is not None and cancel_check():
            raise InferenceCancelled
        with Image.open(io.BytesIO(image_bytes)) as loaded:
            rgba = loaded.convert("RGBA")
        image = rgba.convert("RGB")
        mask = ImageOps.invert(rgba.getchannel("A")).convert("RGB")
        glyph = self._utils.render_glyph_multi(image, mask, [replacement])

        original_width, original_height = image.size
        num_pixel = min(
            self._utils.PIXELS,
            key=lambda value: abs(value - original_width * original_height),
        )
        ratios = self._utils.get_aspect_ratios_dict(num_pixel)
        closest = self._utils.get_closest_ratio(
            original_height,
            original_width,
            self._utils.ASPECT_RATIO_LD_LIST,
        )
        target_height, target_width = ratios[closest]

        hint = np.array(mask.resize((target_width, target_height))) / 255
        condition_image = np.array(glyph.resize((target_width, target_height)).convert("RGB"))
        condition_image = (255 - condition_image) / 255
        resized = image.resize((target_width, target_height))
        condition = self._condition_class(
            condition_type="word_fill",
            condition=[condition_image, hint, resized],
            position_delta=[0, 0],
        )
        generator = torch.Generator(device="cuda").manual_seed(seed)

        def cancel_after_step(
            _pipeline: Any,
            _step: int,
            _timestep: Any,
            callback_state: dict[str, Any],
        ) -> dict[str, Any]:
            if cancel_check is not None and cancel_check():
                raise InferenceCancelled
            return callback_state

        result = self._generate_fill(
            self.pipe,
            prompt=prompt,
            conditions=[condition],
            height=target_height,
            width=target_width,
            generator=generator,
            config_path=str(self.source / "config.yaml"),
            num_inference_steps=steps,
            callback_on_step_end=cancel_after_step,
        ).images[0]
        output = io.BytesIO()
        result.save(output, format="PNG")
        return output.getvalue()

    def cleanup_cancelled_request(self) -> None:
        """Release transient tensors while retaining the loaded model and LoRA."""
        if self.pipe is None:
            return
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def serve(socket_path: Path, runtime_root: Path, cpu_threads: int) -> None:
    """Serve one local GUI over a private Unix socket until terminated."""
    socket_path.unlink(missing_ok=True)
    engine = FluxTextEngine(runtime_root, cpu_threads)
    listener = Listener(str(socket_path), family="AF_UNIX", authkey=AUTH_KEY)
    socket_path.chmod(0o600)
    try:
        while True:
            connection = listener.accept()
            try:
                request = connection.recv()
                operation = request.get("operation")
                if operation == "health":
                    connection.send({"type": "ready"})
                elif operation == "shutdown":
                    connection.send({"type": "stopping"})
                    return
                elif operation == "edit":
                    connection.send({"type": "progress", "message": "正在加载 FLUX-Text 模型…"})
                    engine.load()
                    if _cancel_requested(connection):
                        raise InferenceCancelled
                    connection.send(
                        {
                            "type": "progress",
                            "message": (
                                f"模型已驻留 · Transformer 显存预算 "
                                f"{engine.transformer_budget_mb} MiB · CPU {cpu_threads} 线程"
                            ),
                        }
                    )
                    connection.send({"type": "progress", "message": "正在进行 AI 字形重建…"})
                    steps = int(request["steps"])
                    if not 1 <= steps <= 50:
                        raise ValueError("推理步数必须介于 1 和 50 之间")
                    result = engine.edit(
                        request["image"],
                        request["replacement"],
                        request["prompt"],
                        steps,
                        request["seed"],
                        cancel_check=lambda: _cancel_requested(connection),
                    )
                    connection.send({"type": "result", "image": result})
                else:
                    raise ValueError(f"未知操作：{operation}")
            except InferenceCancelled:
                engine.cleanup_cancelled_request()
                try:
                    connection.send({"type": "cancelled"})
                except (BrokenPipeError, EOFError, OSError):
                    pass
            except Exception as exc:
                try:
                    connection.send(
                        {
                            "type": "error",
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                except (BrokenPipeError, EOFError, OSError):
                    pass
            finally:
                connection.close()
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    arguments = parser.parse_args()
    cpu_threads = configure_process_resources()
    serve(arguments.socket, arguments.runtime_root, cpu_threads)


if __name__ == "__main__":
    main()
