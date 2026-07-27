"""Beadloom photo-to-fuse-bead studio."""

from .core import (
    ConversionOptions,
    Pattern,
    PhysicalDimensions,
    calculate_physical_dimensions,
    convert_image,
    cuda_available,
    suggest_color_count,
)
from .palette import DEFAULT_PALETTE, PaletteColor, load_palette
from .render import (
    OutputFiles,
    can_render_numbered,
    numbered_canvas_size,
    render_pattern,
    render_preview,
    save_pattern,
)

__all__ = [
    "ConversionOptions",
    "DEFAULT_PALETTE",
    "OutputFiles",
    "PaletteColor",
    "Pattern",
    "PhysicalDimensions",
    "can_render_numbered",
    "calculate_physical_dimensions",
    "convert_image",
    "cuda_available",
    "load_palette",
    "numbered_canvas_size",
    "render_pattern",
    "render_preview",
    "save_pattern",
    "suggest_color_count",
]
