import pytest
from beadloom import (
    ConversionOptions,
    PaletteColor,
    Pattern,
    calculate_physical_dimensions,
    convert_image,
    cuda_available,
    suggest_color_count,
)
from PIL import Image

TEST_PALETTE = (
    PaletteColor("K", "Black", (0, 0, 0)),
    PaletteColor("W", "White", (255, 255, 255)),
    PaletteColor("R", "Red", (255, 0, 0)),
)


def test_preserves_aspect_ratio_when_height_is_omitted() -> None:
    image = Image.new("RGB", (80, 40), "red")
    pattern = convert_image(image, ConversionOptions(width=20), TEST_PALETTE)
    assert (pattern.width, pattern.height) == (20, 10)
    assert pattern.bead_count == 200


def test_pixel_size_derives_grid_from_source_pixels() -> None:
    image = Image.new("RGB", (80, 41), "red")

    pattern = convert_image(image, ConversionOptions(pixel_size=10), TEST_PALETTE)

    assert (pattern.width, pattern.height) == (8, 5)


def test_transparent_background_color_does_not_bleed_into_subject() -> None:
    image = Image.new("RGBA", (2, 1))
    image.putdata([(255, 0, 0, 255), (0, 0, 255, 0)])

    pattern = convert_image(
        image,
        ConversionOptions(pixel_size=2, adaptive_colors=False, max_colors=3),
        TEST_PALETTE,
    )

    assert pattern.cells[0][0] == TEST_PALETTE[2]


def test_respects_color_limit_and_transparency() -> None:
    image = Image.new("RGBA", (3, 1))
    image.putdata([(255, 0, 0, 255), (255, 255, 255, 255), (0, 0, 0, 0)])
    pattern = convert_image(
        image,
        ConversionOptions(
            width=3,
            height=1,
            max_colors=2,
            adaptive_colors=False,
            alpha_threshold=64,
        ),
        TEST_PALETTE,
    )
    assert pattern.bead_count == 2
    assert len(pattern.usage) <= 2
    assert pattern.cells[0][2] is None


def test_contain_adds_empty_cells() -> None:
    image = Image.new("RGB", (4, 2), "white")
    pattern = convert_image(
        image,
        ConversionOptions(width=4, height=4, fit="contain"),
        TEST_PALETTE,
    )
    assert pattern.bead_count == 8
    assert all(cell is None for cell in pattern.cells[0])
    assert all(cell is None for cell in pattern.cells[3])


def test_adaptive_color_count_tracks_image_complexity() -> None:
    solid = [(120, 120, 120)] * 1024
    complex_pixels = [
        ((index * 47) % 256, (index * 83) % 256, (index * 131) % 256) for index in range(1024)
    ]

    assert suggest_color_count(complex_pixels, 36) > suggest_color_count(solid, 36)


@pytest.mark.skipif(not cuda_available(), reason="CUDA backend is not installed")
def test_cuda_backend_maps_pixels() -> None:
    image = Image.new("RGB", (8, 4), "red")

    pattern = convert_image(
        image,
        ConversionOptions(width=8, backend="cuda"),
        TEST_PALETTE,
    )

    assert pattern.backend == "cuda"
    assert pattern.bead_count == 32


def test_dither_falls_back_to_cpu() -> None:
    image = Image.new("RGB", (8, 4), "red")

    pattern = convert_image(
        image,
        ConversionOptions(width=8, backend="cuda", dither=True),
        TEST_PALETTE,
    )

    assert pattern.backend == "cpu"


def test_calculates_board_and_occupied_physical_dimensions() -> None:
    red = TEST_PALETTE[2]
    pattern = Pattern(
        width=4,
        height=3,
        cells=(
            (None, None, None, None),
            (None, red, red, None),
            (None, None, red, None),
        ),
    )

    dimensions = calculate_physical_dimensions(pattern, bead_diameter_mm=5.0)

    assert pattern.occupied_bounds == (1, 1, 2, 2)
    assert dimensions.board_width_mm == 20
    assert dimensions.board_height_mm == 15
    assert dimensions.subject_width_mm == 10
    assert dimensions.subject_height_mm == 10


def test_rejects_non_positive_bead_diameter() -> None:
    pattern = Pattern(width=1, height=1, cells=((TEST_PALETTE[0],),))

    with pytest.raises(ValueError, match="拼豆直径"):
        calculate_physical_dimensions(pattern, bead_diameter_mm=0)
