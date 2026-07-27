"""JSON bridge used by Beadloom's Tauri desktop shell."""

from __future__ import annotations

import base64
import json
import sys
from dataclasses import asdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .background import (
    ILLUSTRATION_MODEL,
    background_removal_available,
    remove_portrait_background,
)
from .cartoon import cartoonization_available, cartoonize_portrait
from .core import ConversionOptions, Pattern, calculate_physical_dimensions, convert_image
from .history import HistoryDraft, HistoryRepository, default_history_path
from .palette import (
    BUILTIN_PALETTES,
    DEFAULT_BUILTIN_PALETTE_ID,
    PaletteColor,
    PaletteDefinition,
    get_builtin_palette,
    load_palette,
)
from .render import can_render_numbered, render_preview, save_pattern

JsonObject = dict[str, Any]


def _image_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@lru_cache(maxsize=4)
def _cached_image(path: str, modified_ns: int) -> Image.Image:
    del modified_ns
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGBA").copy()


def _image_cache_key(path: str) -> tuple[str, int]:
    resolved = Path(path).expanduser().resolve()
    return str(resolved), resolved.stat().st_mtime_ns


def _load_image(path: str) -> Image.Image:
    return _cached_image(*_image_cache_key(path)).copy()


def _source_thumbnail(image: Image.Image) -> str:
    thumbnail = image.copy()
    thumbnail.thumbnail((1_600, 1_200), Image.Resampling.LANCZOS)
    return _image_data_url(thumbnail)


def _palette_payload(definition: PaletteDefinition) -> JsonObject:
    return {
        "id": definition.id,
        "name": definition.name,
        "short_name": definition.short_name,
        "description": definition.description,
        "matchable_size": len(definition.colors),
        "catalog_size": definition.catalog_size,
        "specification": definition.specification,
        "source_url": definition.source_url,
        "verified_at": definition.verified_at,
        "notice": definition.notice,
        "license_name": definition.license_name,
        "license_url": definition.license_url,
        "custom": False,
    }


def _palette(request: JsonObject) -> tuple[tuple[PaletteColor, ...], JsonObject]:
    palette_path = request.get("palette_path")
    if palette_path:
        path = Path(str(palette_path)).expanduser()
        colors = load_palette(path)
        return colors, {
            "id": "custom",
            "name": path.stem,
            "short_name": path.stem,
            "description": "从 CSV 导入的自定义色板。",
            "matchable_size": len(colors),
            "catalog_size": len(colors),
            "specification": "自定义",
            "source_url": None,
            "verified_at": None,
            "notice": str(path),
            "license_name": None,
            "license_url": None,
            "custom": True,
        }
    definition = get_builtin_palette(str(request.get("palette_id") or DEFAULT_BUILTIN_PALETTE_ID))
    return definition.colors, _palette_payload(definition)


def _conversion_options(request: JsonObject) -> ConversionOptions:
    requested_backend = str(request.get("backend", "cpu"))
    return ConversionOptions(
        pixel_size=int(request.get("pixel_size", 8)),
        max_colors=int(request.get("max_colors", 16)),
        adaptive_colors=bool(request.get("adaptive_colors", True)),
        dither=bool(request.get("dither", False)),
        alpha_threshold=int(request.get("alpha_threshold", 64)),
        preserve_detail=bool(request.get("preserve_detail", True)),
        backend="cuda" if requested_backend == "cuda" else "cpu",
    )


@lru_cache(maxsize=4)
def _cached_prepared_image(
    path: str,
    modified_ns: int,
    subject_separation: bool,
    subject_threshold: int,
    subject_model: str,
    cartoonized: bool,
) -> Image.Image:
    prepared = _cached_image(path, modified_ns).copy()
    if subject_separation:
        prepared = remove_portrait_background(
            prepared,
            threshold=subject_threshold,
            model=subject_model,
        )
    if cartoonized:
        prepared = cartoonize_portrait(prepared)
    return prepared


def _prepared_image(path: str, request: JsonObject) -> Image.Image:
    return _cached_prepared_image(
        *_image_cache_key(path),
        bool(request.get("subject_separation", False)),
        int(request.get("subject_threshold", 24)),
        str(request.get("subject_model", ILLUSTRATION_MODEL)),
        bool(request.get("cartoonized", False)),
    ).copy()


def _pattern_payload(
    pattern: Pattern,
    *,
    bead_diameter_mm: float,
    preview_data_url: str,
    palette: JsonObject,
) -> JsonObject:
    dimensions = calculate_physical_dimensions(pattern, bead_diameter_mm)
    usage = sorted(pattern.usage.items(), key=lambda item: (-item[1], item[0].code))
    return {
        "preview_data_url": preview_data_url,
        "grid_width": pattern.width,
        "grid_height": pattern.height,
        "bead_count": pattern.bead_count,
        "occupied_width": dimensions.occupied_width,
        "occupied_height": dimensions.occupied_height,
        "board_width_mm": dimensions.board_width_mm,
        "board_height_mm": dimensions.board_height_mm,
        "subject_width_mm": dimensions.subject_width_mm,
        "subject_height_mm": dimensions.subject_height_mm,
        "backend": pattern.backend,
        "palette_size": palette["matchable_size"],
        "palette": palette,
        "numbered_pattern_available": can_render_numbered(pattern),
        "colors": [
            {
                "code": color.code,
                "name": color.name,
                "hex": color.hex,
                "count": count,
            }
            for color, count in usage
        ],
    }


def _convert(
    request: JsonObject,
) -> tuple[Image.Image, Image.Image, Pattern, tuple[PaletteColor, ...], JsonObject]:
    source_path = str(request["source_path"])
    source = _load_image(source_path)
    prepared = _prepared_image(source_path, request)
    palette, palette_metadata = _palette(request)
    pattern = convert_image(prepared, _conversion_options(request), palette)
    return source, prepared, pattern, palette, palette_metadata


def _inspect(request: JsonObject) -> JsonObject:
    source = _load_image(str(request["source_path"]))
    return {
        "source_path": str(Path(str(request["source_path"])).expanduser().resolve()),
        "source_width": source.width,
        "source_height": source.height,
        "source_data_url": _source_thumbnail(source),
    }


def _preview(request: JsonObject) -> JsonObject:
    source, _prepared, pattern, _palette, palette_metadata = _convert(request)
    preview_scale = max(1, min(16, round(960 / max(pattern.width, pattern.height))))
    preview = render_preview(pattern, preview_scale)
    return {
        **_inspect(request),
        **_pattern_payload(
            pattern,
            bead_diameter_mm=float(request.get("bead_diameter_mm", 5.0)),
            preview_data_url=_image_data_url(preview),
            palette=palette_metadata,
        ),
        "source_width": source.width,
        "source_height": source.height,
    }


def _export(request: JsonObject) -> JsonObject:
    source, _prepared, pattern, _palette, palette_metadata = _convert(request)
    output_dir = Path(str(request["output_dir"])).expanduser().resolve()
    output_stem = str(request.get("output_stem") or Path(str(request["source_path"])).stem)
    bead_diameter_mm = float(request.get("bead_diameter_mm", 5.0))
    files = save_pattern(
        pattern,
        output_dir,
        output_stem,
        bead_diameter_mm=bead_diameter_mm,
    )
    dimensions = calculate_physical_dimensions(pattern, bead_diameter_mm)
    options = _conversion_options(request)
    repository = HistoryRepository(
        Path(str(request["history_path"])).expanduser() if request.get("history_path") else None
    )
    entry = repository.add(
        HistoryDraft(
            source_path=str(Path(str(request["source_path"])).expanduser().resolve()),
            output_dir=str(output_dir),
            output_stem=output_stem,
            source_width=source.width,
            source_height=source.height,
            pixel_size=options.pixel_size or 1,
            grid_width=pattern.width,
            grid_height=pattern.height,
            occupied_width=dimensions.occupied_width,
            occupied_height=dimensions.occupied_height,
            bead_diameter_mm=bead_diameter_mm,
            board_width_mm=dimensions.board_width_mm,
            board_height_mm=dimensions.board_height_mm,
            subject_width_mm=dimensions.subject_width_mm,
            subject_height_mm=dimensions.subject_height_mm,
            bead_count=pattern.bead_count,
            color_count=len(pattern.usage),
            adaptive_colors=options.adaptive_colors,
            dither=options.dither,
            preserve_detail=options.preserve_detail,
            subject_separation=bool(request.get("subject_separation", False)),
            subject_model=str(request.get("subject_model", ILLUSTRATION_MODEL)),
            cartoonized=bool(request.get("cartoonized", False)),
            alpha_threshold=options.alpha_threshold,
            backend=pattern.backend,
            preview_path=str(files.preview),
            pattern_path=None if files.pattern is None else str(files.pattern),
            csv_path=str(files.csv),
            json_path=str(files.json),
        )
    )
    preview_scale = max(1, min(16, round(960 / max(pattern.width, pattern.height))))
    return {
        **_pattern_payload(
            pattern,
            bead_diameter_mm=bead_diameter_mm,
            preview_data_url=_image_data_url(render_preview(pattern, preview_scale)),
            palette=palette_metadata,
        ),
        "history_id": entry.id,
        "files": {
            "preview": str(files.preview),
            "pattern": None if files.pattern is None else str(files.pattern),
            "csv": str(files.csv),
            "json": str(files.json),
        },
    }


def _history(request: JsonObject) -> JsonObject:
    repository = HistoryRepository(
        Path(str(request["history_path"])).expanduser() if request.get("history_path") else None
    )
    entries = [
        {
            "id": entry.id,
            "created_at": entry.created_at,
            **asdict(entry.draft),
        }
        for entry in repository.recent(int(request.get("limit", 30)))
    ]
    return {
        "database_path": str(repository.path),
        "entries": entries,
    }


def handle_request(request: JsonObject) -> JsonObject:
    """Handle one desktop request without requiring the Tauri runtime."""
    action = request.get("action")
    if action == "capabilities":
        from .core import cuda_available

        return {
            "cuda": cuda_available(),
            "subject_separation": background_removal_available(),
            "cartoonization": cartoonization_available(),
            "history_path": str(default_history_path()),
            "default_palette_id": DEFAULT_BUILTIN_PALETTE_ID,
            "palettes": [_palette_payload(definition) for definition in BUILTIN_PALETTES],
        }
    if action == "inspect":
        return _inspect(request)
    if action == "preview":
        return _preview(request)
    if action == "export":
        return _export(request)
    if action == "history":
        return _history(request)
    raise ValueError(f"不支持的桌面操作：{action!r}")


def main() -> None:
    """Serve newline-delimited JSON requests until the desktop shell exits."""
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("请求必须是 JSON 对象")
            response: JsonObject = {"ok": True, "data": handle_request(request)}
        except Exception as error:
            response = {"ok": False, "error": str(error)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
