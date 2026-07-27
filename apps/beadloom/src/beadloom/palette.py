"""Color palettes for Beadloom."""

import csv
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class PaletteColor:
    """One purchasable bead color."""

    code: str
    name: str
    rgb: tuple[int, int, int]

    @property
    def hex(self) -> str:
        """Return the color as a CSS-style hexadecimal value."""
        return f"#{self.rgb[0]:02X}{self.rgb[1]:02X}{self.rgb[2]:02X}"


@dataclass(frozen=True, slots=True)
class PaletteDefinition:
    """Metadata and colors for a selectable built-in palette."""

    id: str
    name: str
    short_name: str
    description: str
    colors: tuple[PaletteColor, ...]
    catalog_size: int
    specification: str
    source_url: str | None = None
    verified_at: str | None = None
    notice: str | None = None
    license_name: str | None = None
    license_url: str | None = None


# A brand-neutral starter palette. Import a manufacturer palette for exact stock codes.
DEFAULT_PALETTE = (
    PaletteColor("B01", "Black", (30, 31, 35)),
    PaletteColor("B02", "Charcoal", (70, 72, 78)),
    PaletteColor("B03", "Gray", (126, 130, 137)),
    PaletteColor("B04", "Silver", (185, 188, 190)),
    PaletteColor("B05", "White", (245, 244, 238)),
    PaletteColor("B06", "Cream", (250, 235, 190)),
    PaletteColor("B07", "Tan", (210, 169, 114)),
    PaletteColor("B08", "Brown", (116, 75, 52)),
    PaletteColor("B09", "Dark brown", (69, 45, 38)),
    PaletteColor("B10", "Peach", (244, 168, 131)),
    PaletteColor("B11", "Coral", (239, 107, 96)),
    PaletteColor("B12", "Red", (207, 45, 54)),
    PaletteColor("B13", "Dark red", (126, 30, 43)),
    PaletteColor("B14", "Orange", (239, 108, 39)),
    PaletteColor("B15", "Yellow", (246, 205, 55)),
    PaletteColor("B16", "Light yellow", (252, 231, 132)),
    PaletteColor("B17", "Lime", (165, 202, 62)),
    PaletteColor("B18", "Green", (55, 157, 84)),
    PaletteColor("B19", "Dark green", (24, 92, 65)),
    PaletteColor("B20", "Mint", (136, 211, 170)),
    PaletteColor("B21", "Cyan", (66, 185, 190)),
    PaletteColor("B22", "Light blue", (116, 190, 222)),
    PaletteColor("B23", "Blue", (48, 105, 178)),
    PaletteColor("B24", "Dark blue", (37, 55, 106)),
    PaletteColor("B25", "Lavender", (167, 145, 203)),
    PaletteColor("B26", "Purple", (111, 64, 151)),
    PaletteColor("B27", "Dark purple", (69, 43, 91)),
    PaletteColor("B28", "Pink", (237, 145, 183)),
    PaletteColor("B29", "Hot pink", (211, 62, 131)),
    PaletteColor("B30", "Magenta", (151, 44, 110)),
    PaletteColor("B31", "Olive", (111, 118, 55)),
    PaletteColor("B32", "Mustard", (196, 151, 47)),
    PaletteColor("B33", "Teal", (27, 115, 121)),
    PaletteColor("B34", "Navy", (28, 42, 73)),
    PaletteColor("B35", "Sky", (179, 220, 232)),
    PaletteColor("B36", "Blush", (248, 207, 199)),
)


def _parse_hex(value: str, line_number: int) -> tuple[int, int, int]:
    value = value.strip().removeprefix("#")
    if len(value) != 6:
        raise ValueError(f"色板第 {line_number} 行：hex 必须是 6 位颜色值")
    try:
        return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))  # type: ignore[return-value]
    except ValueError as error:
        raise ValueError(f"色板第 {line_number} 行：hex 颜色值无效") from error


def _read_palette(file: Iterable[str]) -> tuple[PaletteColor, ...]:
    reader = csv.DictReader(file)
    required = {"code", "name", "hex"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("色板 CSV 必须包含 code、name、hex 三列")

    colors = []
    seen_codes: set[str] = set()
    for line_number, row in enumerate(reader, start=2):
        code = (row["code"] or "").strip()
        name = (row["name"] or "").strip()
        if not code or not name:
            raise ValueError(f"色板第 {line_number} 行：code 和 name 不能为空")
        if code in seen_codes:
            raise ValueError(f"色板第 {line_number} 行：编号 {code!r} 重复")
        seen_codes.add(code)
        colors.append(PaletteColor(code, name, _parse_hex(row["hex"] or "", line_number)))

    if len(colors) < 2:
        raise ValueError("色板至少需要 2 种颜色")
    return tuple(colors)


def load_palette(path: Path) -> tuple[PaletteColor, ...]:
    """Load a palette CSV with code, name, and hex columns."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return _read_palette(file)


def _load_bundled_palette(filename: str) -> tuple[PaletteColor, ...]:
    resource = files("beadloom").joinpath("palettes", filename)
    with resource.open("r", encoding="utf-8-sig") as file:
        return _read_palette(file)


ARTKAL_S_RGB_2024 = _load_bundled_palette("artkal_s_rgb_2024.csv")
MARD_STANDARD_221 = _load_bundled_palette("mard_standard_221.csv")

BUILTIN_PALETTES = (
    PaletteDefinition(
        id="mard-standard-221",
        name="MARD 标准 · 221 色",
        short_name="MARD 221",
        description="国内常用 A–H、M 色号，适合 2.6 mm 小豆图纸。",
        colors=MARD_STANDARD_221,
        catalog_size=291,
        specification="2.6 mm Mini",
        source_url="https://www.pixel-beads.com/zh-tw/mard-bead-color-chart",
        verified_at="2026-07-28",
        notice="标准系列 221 色；完整体系另含 70 个扩展色，共 291 色。HEX 为屏幕参考值。",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PaletteDefinition(
        id="artkal-s-midi-2024",
        name="Artkal S · 5 mm 官方 RGB",
        short_name="Artkal S",
        description="货号可直接用于备料，适合常见 5 mm 拼豆。",
        colors=ARTKAL_S_RGB_2024,
        catalog_size=225,
        specification="5 mm Midi",
        source_url="https://www.artkalfusebeads.com/pages/s-color-chart",
        verified_at="2026-07-28",
        notice="官方 RGB 表含 173 个可匹配色；金、银、铜等效果色未提供 RGB。",
    ),
    PaletteDefinition(
        id="starter-36",
        name="通用基础 · 36 色",
        short_name="通用 36",
        description="品牌无关的快速草图色板，不对应具体商品货号。",
        colors=DEFAULT_PALETTE,
        catalog_size=36,
        specification="通用",
    ),
)

DEFAULT_BUILTIN_PALETTE_ID = BUILTIN_PALETTES[0].id
BUILTIN_PALETTES_BY_ID = {definition.id: definition for definition in BUILTIN_PALETTES}


def get_builtin_palette(palette_id: str) -> PaletteDefinition:
    """Return a built-in palette by its stable identifier."""
    try:
        return BUILTIN_PALETTES_BY_ID[palette_id]
    except KeyError as error:
        raise ValueError(f"未知的内置色板：{palette_id}") from error
