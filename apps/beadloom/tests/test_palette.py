import pytest
from beadloom import load_palette
from beadloom.palette import DEFAULT_BUILTIN_PALETTE_ID, get_builtin_palette


def test_loads_custom_palette(tmp_path) -> None:
    path = tmp_path / "palette.csv"
    path.write_text("code,name,hex\nA,Apple,#FF0000\nB,Black,000000\n", encoding="utf-8")
    palette = load_palette(path)
    assert palette[0].rgb == (255, 0, 0)
    assert palette[1].hex == "#000000"


def test_rejects_duplicate_palette_codes(tmp_path) -> None:
    path = tmp_path / "palette.csv"
    path.write_text("code,name,hex\nA,Apple,FF0000\nA,Amber,FFFF00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_palette(path)


def test_artkal_builtin_uses_official_rgb_reference() -> None:
    palette = get_builtin_palette("artkal-s-midi-2024")

    assert palette.id == "artkal-s-midi-2024"
    assert palette.catalog_size == 225
    assert len(palette.colors) == 173
    assert palette.colors[0].code == "S01"
    assert palette.colors[0].rgb == (255, 255, 255)
    assert palette.colors[-1].code == "SE17"
    assert palette.colors[-1].rgb == (93, 42, 44)


def test_mard_standard_builtin_is_the_domestic_default() -> None:
    palette = get_builtin_palette(DEFAULT_BUILTIN_PALETTE_ID)

    assert palette.id == "mard-standard-221"
    assert palette.catalog_size == 291
    assert len(palette.colors) == 221
    assert palette.colors[0].code == "A1"
    assert palette.colors[-1].code == "M15"
