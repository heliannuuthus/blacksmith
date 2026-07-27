import json

from beadloom import (
    ConversionOptions,
    PaletteColor,
    Pattern,
    can_render_numbered,
    convert_image,
    save_pattern,
)
from PIL import Image


def test_saves_complete_pattern_bundle(tmp_path) -> None:
    pattern = convert_image(
        Image.new("RGB", (8, 4), "#E45745"),
        ConversionOptions(width=8, max_colors=4),
    )

    files = save_pattern(pattern, tmp_path, "sample", bead_diameter_mm=2.5)

    assert files.preview.is_file()
    assert files.pattern is not None
    assert files.pattern.is_file()
    assert files.csv.is_file()
    assert files.json.is_file()
    payload = json.loads(files.json.read_text(encoding="utf-8"))
    assert payload["width"] == 8
    assert payload["height"] == 4
    assert payload["bead_count"] == 32
    assert payload["physical_dimensions"]["bead_diameter_mm"] == 2.5
    assert payload["physical_dimensions"]["board_width_mm"] == 20
    assert payload["physical_dimensions"]["board_height_mm"] == 10


def test_accepts_tall_pattern_over_old_fixed_limit() -> None:
    color = PaletteColor("A", "Amber", (220, 160, 40))
    pattern = Pattern(
        width=118,
        height=256,
        cells=tuple(tuple(color for _ in range(118)) for _ in range(256)),
    )

    assert can_render_numbered(pattern, cell_size=18)


def test_skips_canvas_beyond_safe_raster_dimension(tmp_path) -> None:
    color = PaletteColor("A", "Amber", (220, 160, 40))
    pattern = Pattern(
        width=600,
        height=1,
        cells=(tuple(color for _ in range(600)),),
    )

    files = save_pattern(pattern, tmp_path, "large")

    assert files.pattern is None
    assert files.preview.is_file()
    assert files.csv.is_file()
    assert files.json.is_file()
