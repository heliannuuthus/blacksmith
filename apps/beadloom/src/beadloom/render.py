"""Render Beadloom patterns to images and data files."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .core import Pattern, calculate_physical_dimensions
from .palette import PaletteColor

MAX_NUMBERED_CANVAS_DIMENSION = 16_384
MAX_NUMBERED_CANVAS_PIXELS = 64_000_000


@dataclass(frozen=True, slots=True)
class OutputFiles:
    """Files produced for one bead pattern."""

    preview: Path
    pattern: Path | None
    csv: Path
    json: Path


def _text_color(color: PaletteColor) -> str:
    red, green, blue = color.rgb
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#17232B" if luminance > 150 else "#FFFFFF"


def render_preview(pattern: Pattern, scale: int = 14) -> Image.Image:
    """Render an ungridded pixel-art preview."""
    if scale < 1:
        raise ValueError("预览缩放必须大于 0")
    image = Image.new("RGBA", (pattern.width * scale, pattern.height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for y, row in enumerate(pattern.cells):
        for x, color in enumerate(row):
            if color is not None:
                draw.rectangle(
                    (x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1),
                    fill=(*color.rgb, 255),
                )
    return image


def numbered_canvas_size(pattern: Pattern, cell_size: int = 28) -> tuple[int, int]:
    """Return the final pixel dimensions of the numbered pattern canvas."""
    legend_count = len(pattern.usage)
    columns = min(4, max(1, legend_count))
    rows = (legend_count + columns - 1) // columns
    grid_width = pattern.width * cell_size
    grid_height = pattern.height * cell_size
    return max(grid_width, columns * 180), grid_height + 44 + rows * 24


def can_render_numbered(pattern: Pattern, cell_size: int = 28) -> bool:
    """Return whether a numbered canvas fits the safe raster budget."""
    width, height = numbered_canvas_size(pattern, cell_size)
    return (
        width <= MAX_NUMBERED_CANVAS_DIMENSION
        and height <= MAX_NUMBERED_CANVAS_DIMENSION
        and width * height <= MAX_NUMBERED_CANVAS_PIXELS
    )


def render_pattern(pattern: Pattern, cell_size: int = 28) -> Image.Image:
    """Render a numbered, printable grid with a usage legend."""
    if cell_size < 16:
        raise ValueError("图纸格子尺寸至少为 16")
    font = ImageFont.load_default()
    grid_width = pattern.width * cell_size
    grid_height = pattern.height * cell_size
    legend = sorted(pattern.usage.items(), key=lambda item: item[0].code)
    columns = min(4, max(1, len(legend)))
    canvas_width, canvas_height = numbered_canvas_size(pattern, cell_size)
    image = Image.new("RGB", (canvas_width, canvas_height), "#FFFDF8")
    draw = ImageDraw.Draw(image)

    for y, row in enumerate(pattern.cells):
        for x, color in enumerate(row):
            left, top = x * cell_size, y * cell_size
            right, bottom = left + cell_size, top + cell_size
            if color is None:
                draw.rectangle((left, top, right, bottom), fill="#FAF7F1")
                draw.line((left, top, right, bottom), fill="#DED8CF")
            else:
                draw.rectangle((left, top, right, bottom), fill=color.rgb)
                draw.text(
                    ((left + right) / 2, (top + bottom) / 2),
                    color.code[:4],
                    fill=_text_color(color),
                    font=font,
                    anchor="mm",
                )

    for x in range(pattern.width + 1):
        width = 2 if x % 5 == 0 else 1
        draw.line((x * cell_size, 0, x * cell_size, grid_height), fill="#34454F", width=width)
    for y in range(pattern.height + 1):
        width = 2 if y % 5 == 0 else 1
        draw.line((0, y * cell_size, grid_width, y * cell_size), fill="#34454F", width=width)

    draw.text(
        (8, grid_height + 8),
        f"{pattern.width} x {pattern.height} grid | {pattern.bead_count} beads",
        fill="#17232B",
        font=font,
    )
    column_width = canvas_width / columns
    for index, (color, count) in enumerate(legend):
        column = index % columns
        legend_row = index // columns
        x = round(column * column_width) + 8
        y = grid_height + 30 + legend_row * 24
        draw.rectangle((x, y, x + 14, y + 14), fill=color.rgb, outline="#34454F")
        draw.text(
            (x + 20, y + 2),
            f"{color.code} {color.name} x {count}",
            fill="#17232B",
            font=font,
        )
    return image


def _write_csv(pattern: Pattern, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(
            [color.code if color is not None else "" for color in row] for row in pattern.cells
        )


def _write_json(pattern: Pattern, path: Path, bead_diameter_mm: float) -> None:
    usage = sorted(pattern.usage.items(), key=lambda item: item[0].code)
    dimensions = calculate_physical_dimensions(pattern, bead_diameter_mm)
    payload = {
        "width": pattern.width,
        "height": pattern.height,
        "bead_count": pattern.bead_count,
        "physical_dimensions": {
            "bead_diameter_mm": dimensions.bead_diameter_mm,
            "board_width_mm": dimensions.board_width_mm,
            "board_height_mm": dimensions.board_height_mm,
            "occupied_width_cells": dimensions.occupied_width,
            "occupied_height_cells": dimensions.occupied_height,
            "subject_width_mm": dimensions.subject_width_mm,
            "subject_height_mm": dimensions.subject_height_mm,
        },
        "colors": [
            {"code": color.code, "name": color.name, "hex": color.hex, "count": count}
            for color, count in usage
        ],
        "grid": [
            [color.code if color is not None else None for color in row] for row in pattern.cells
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_pattern(
    pattern: Pattern,
    output_dir: Path,
    stem: str,
    *,
    preview_scale: int = 14,
    cell_size: int = 28,
    bead_diameter_mm: float = 5.0,
) -> OutputFiles:
    """Save the preview, printable pattern, CSV grid, and JSON manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    numbered_pattern = can_render_numbered(pattern, cell_size)
    files = OutputFiles(
        preview=output_dir / f"{stem}.pixel.png",
        pattern=output_dir / f"{stem}.pattern.png" if numbered_pattern else None,
        csv=output_dir / f"{stem}.grid.csv",
        json=output_dir / f"{stem}.json",
    )
    render_preview(pattern, preview_scale if numbered_pattern else 1).save(files.preview)
    if files.pattern is not None:
        render_pattern(pattern, cell_size).save(files.pattern)
    _write_csv(pattern, files.csv)
    _write_json(pattern, files.json, bead_diameter_mm)
    return files
