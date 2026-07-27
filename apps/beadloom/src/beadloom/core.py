"""Photo resizing, palette selection, and bead-grid conversion."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, log2, pow, sqrt
from typing import Literal, Sequence

from PIL import Image, ImageFilter, ImageOps

from .palette import DEFAULT_PALETTE, PaletteColor

FitMode = Literal["crop", "contain", "stretch"]
ConversionBackend = Literal["cpu", "cuda"]
Cell = PaletteColor | None


@dataclass(frozen=True, slots=True)
class ConversionOptions:
    """Controls the target bead grid and color conversion."""

    width: int = 64
    height: int | None = None
    pixel_size: int | None = None
    max_colors: int = 16
    adaptive_colors: bool = True
    dither: bool = False
    fit: FitMode = "crop"
    alpha_threshold: int = 64
    preserve_detail: bool = False
    backend: ConversionBackend = "cpu"

    def __post_init__(self) -> None:
        if not 1 <= self.width <= 200:
            raise ValueError("宽度必须在 1 到 200 之间")
        if self.height is not None and not 1 <= self.height <= 200:
            raise ValueError("高度必须在 1 到 200 之间")
        if self.pixel_size is not None and self.pixel_size < 1:
            raise ValueError("每颗拼豆对应的像素尺寸必须大于 0")
        if self.max_colors < 2:
            raise ValueError("颜色数至少为 2")
        if not 0 <= self.alpha_threshold <= 255:
            raise ValueError("透明度阈值必须在 0 到 255 之间")
        if self.backend not in ("cpu", "cuda"):
            raise ValueError("转换后端必须是 cpu 或 cuda")


@dataclass(frozen=True, slots=True)
class Pattern:
    """A converted bead grid."""

    width: int
    height: int
    cells: tuple[tuple[Cell, ...], ...]
    backend: ConversionBackend = "cpu"

    @property
    def usage(self) -> Counter[PaletteColor]:
        """Count beads by palette color."""
        return Counter(cell for row in self.cells for cell in row if cell is not None)

    @property
    def bead_count(self) -> int:
        """Return the number of non-empty cells."""
        return sum(self.usage.values())

    @property
    def occupied_bounds(self) -> tuple[int, int, int, int] | None:
        """Return left, top, width, and height of the non-empty bead area."""
        left, top = self.width, self.height
        right = bottom = -1
        for y, row in enumerate(self.cells):
            for x, cell in enumerate(row):
                if cell is None:
                    continue
                left = min(left, x)
                top = min(top, y)
                right = max(right, x)
                bottom = max(bottom, y)
        if right < 0:
            return None
        return left, top, right - left + 1, bottom - top + 1


@dataclass(frozen=True, slots=True)
class PhysicalDimensions:
    """Physical board and occupied-subject dimensions in millimetres."""

    bead_diameter_mm: float
    grid_width: int
    grid_height: int
    occupied_width: int
    occupied_height: int

    @property
    def board_width_mm(self) -> float:
        return self.grid_width * self.bead_diameter_mm

    @property
    def board_height_mm(self) -> float:
        return self.grid_height * self.bead_diameter_mm

    @property
    def subject_width_mm(self) -> float:
        return self.occupied_width * self.bead_diameter_mm

    @property
    def subject_height_mm(self) -> float:
        return self.occupied_height * self.bead_diameter_mm


def calculate_physical_dimensions(
    pattern: Pattern,
    bead_diameter_mm: float = 5.0,
) -> PhysicalDimensions:
    """Calculate board and non-transparent subject size for a bead pattern."""
    if bead_diameter_mm <= 0:
        raise ValueError("拼豆直径必须大于 0")
    bounds = pattern.occupied_bounds
    occupied_width = 0 if bounds is None else bounds[2]
    occupied_height = 0 if bounds is None else bounds[3]
    return PhysicalDimensions(
        bead_diameter_mm=bead_diameter_mm,
        grid_width=pattern.width,
        grid_height=pattern.height,
        occupied_width=occupied_width,
        occupied_height=occupied_height,
    )


def _target_size(image: Image.Image, options: ConversionOptions) -> tuple[int, int]:
    if options.pixel_size is not None:
        width = ceil(image.width / options.pixel_size)
        height = ceil(image.height / options.pixel_size)
        return width, height
    if options.height is not None:
        return options.width, options.height
    aspect_height = round(image.height * options.width / image.width)
    return options.width, max(1, min(200, aspect_height))


def _resize_image(
    image: Image.Image,
    size: tuple[int, int],
    fit: FitMode,
    exact_size: bool,
    preserve_detail: bool,
    pixel_sampling: bool,
) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGBA")
    if pixel_sampling:
        # Resize premultiplied color channels so RGB values hidden in
        # transparent background pixels cannot bleed into subject edges.
        resized = image.convert("RGBa").resize(size, Image.Resampling.BOX).convert("RGBA")
    elif not exact_size or fit == "stretch":
        resized = image.resize(size, Image.Resampling.LANCZOS)
    elif fit == "crop":
        resized = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    else:
        contained = image.copy()
        contained.thumbnail(size, Image.Resampling.LANCZOS)
        resized = Image.new("RGBA", size, (255, 255, 255, 0))
        offset = ((size[0] - contained.width) // 2, (size[1] - contained.height) // 2)
        resized.alpha_composite(contained, offset)

    if not preserve_detail:
        return resized
    alpha = resized.getchannel("A")
    sharpened = resized.convert("RGB").filter(
        ImageFilter.UnsharpMask(radius=0.7, percent=150, threshold=2)
    )
    sharpened.putalpha(alpha)
    return sharpened


def _pivot(value: float) -> float:
    return pow((value + 0.055) / 1.055, 2.4) if value > 0.04045 else value / 12.92


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    red, green, blue = (_pivot(channel / 255) for channel in rgb)
    x = (red * 0.4124 + green * 0.3576 + blue * 0.1805) / 0.95047
    y = red * 0.2126 + green * 0.7152 + blue * 0.0722
    z = (red * 0.0193 + green * 0.1192 + blue * 0.9505) / 1.08883

    def transform(value: float) -> float:
        return pow(value, 1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116

    x, y, z = transform(x), transform(y), transform(z)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _distance(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    return sum((left - right) ** 2 for left, right in zip(first, second, strict=True))


def _choose_palette(
    pixels: Sequence[tuple[int, int, int]], palette: Sequence[PaletteColor], limit: int
) -> tuple[PaletteColor, ...]:
    """Greedily choose the palette subset that best represents the source image."""
    if limit >= len(palette):
        return tuple(palette)

    histogram = Counter(pixels)
    # Sublinear weighting stops large backgrounds from erasing small, important
    # accents such as eyes, outlines, jewelry, or text.
    source = [(_rgb_to_lab(rgb), count**0.72) for rgb, count in histogram.items()]
    palette_labs = [_rgb_to_lab(color.rgb) for color in palette]
    first = min(
        range(len(palette)),
        key=lambda index: sum(_distance(lab, palette_labs[index]) * count for lab, count in source),
    )
    selected = [first]
    best_distances = [_distance(lab, palette_labs[first]) for lab, _ in source]

    while len(selected) < limit:
        candidate = min(
            (index for index in range(len(palette)) if index not in selected),
            key=lambda index: sum(
                min(best, _distance(lab, palette_labs[index])) * count
                for best, (lab, count) in zip(best_distances, source, strict=True)
            ),
        )
        selected.append(candidate)
        best_distances = [
            min(best, _distance(lab, palette_labs[candidate]))
            for best, (lab, _) in zip(best_distances, source, strict=True)
        ]
    return tuple(palette[index] for index in selected)


def suggest_color_count(pixels: Sequence[tuple[int, int, int]], palette_size: int) -> int:
    """Suggest a practical color count from image entropy and grid size."""
    if palette_size < 2:
        raise ValueError("色板至少需要 2 种颜色")
    if not pixels:
        return min(2, palette_size)

    # Bucket nearby source colors so camera noise does not look like meaningful
    # bead-color complexity.
    histogram = Counter((red // 24, green // 24, blue // 24) for red, green, blue in pixels)
    total = len(pixels)
    probabilities = [count / total for count in histogram.values()]
    entropy = -sum(probability * log2(probability) for probability in probabilities)
    significant = sum(probability >= 0.0025 for probability in probabilities)
    complexity_target = round(4 + entropy * 2.2 + min(significant, 24) * 0.12)
    grid_capacity = max(4, round(sqrt(total) * 0.55))
    return max(2, min(palette_size, 32, grid_capacity, complexity_target))


def _map_with_pillow(
    image: Image.Image,
    colors: Sequence[PaletteColor],
    alpha_threshold: int,
    dither: bool,
) -> tuple[tuple[Cell, ...], ...]:
    """Map all pixels in Pillow's C implementation instead of a Python loop."""
    lookup = list(colors) + [colors[-1]] * (256 - len(colors))
    palette_image = Image.new("P", (1, 1))
    palette_image.putpalette([channel for color in lookup for channel in color.rgb])
    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    indexed = image.convert("RGB").quantize(palette=palette_image, dither=dither_mode)
    indices = indexed.tobytes()
    alpha = image.getchannel("A").tobytes()

    rows: list[tuple[Cell, ...]] = []
    for y in range(image.height):
        start = y * image.width
        rows.append(
            tuple(
                None if alpha[index] < alpha_threshold else lookup[indices[index]]
                for index in range(start, start + image.width)
            )
        )
    return tuple(rows)


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    """Return whether the optional CuPy CUDA backend can use a device."""
    try:
        import cupy  # type: ignore[import-not-found,import-untyped]

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return False
        # Device enumeration alone can succeed without the toolkit pieces
        # required to compile and execute kernels.
        probe = cupy.asarray([1], dtype=cupy.float32)
        return bool(cupy.asnumpy(probe + 1)[0] == 2)
    except (ImportError, OSError, RuntimeError):
        return False


def _map_with_cuda(
    image: Image.Image,
    colors: Sequence[PaletteColor],
    alpha_threshold: int,
) -> tuple[tuple[Cell, ...], ...]:
    """Map pixels to their nearest palette color in RGB space on CUDA."""
    try:
        import cupy  # type: ignore[import-not-found,import-untyped]
        import numpy  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("CUDA 加速需要安装 beadloom[gpu]") from error

    host_pixels = numpy.frombuffer(image.tobytes(), dtype=numpy.uint8).reshape(-1, 4)
    pixels = cupy.asarray(host_pixels, dtype=cupy.uint8)
    palette = cupy.asarray([color.rgb for color in colors], dtype=cupy.uint8)
    indices = cupy.empty(host_pixels.shape[0], dtype=cupy.uint8)
    kernel = cupy.RawKernel(
        r"""
        extern "C" __global__
        void map_palette(
            const unsigned char* pixels,
            const int pixel_count,
            const unsigned char* palette,
            const int color_count,
            unsigned char* output
        ) {
            const int index = blockDim.x * blockIdx.x + threadIdx.x;
            if (index >= pixel_count) {
                return;
            }
            const int pixel_offset = index * 4;
            const int red = pixels[pixel_offset];
            const int green = pixels[pixel_offset + 1];
            const int blue = pixels[pixel_offset + 2];
            int best_distance = 2147483647;
            int best_color = 0;
            for (int color = 0; color < color_count; ++color) {
                const int palette_offset = color * 3;
                const int dr = red - palette[palette_offset];
                const int dg = green - palette[palette_offset + 1];
                const int db = blue - palette[palette_offset + 2];
                const int distance = dr * dr + dg * dg + db * db;
                if (distance < best_distance) {
                    best_distance = distance;
                    best_color = color;
                }
            }
            output[index] = static_cast<unsigned char>(best_color);
        }
        """,
        "map_palette",
    )
    threads = 256
    blocks = (host_pixels.shape[0] + threads - 1) // threads
    kernel(
        (blocks,),
        (threads,),
        (
            pixels,
            numpy.int32(host_pixels.shape[0]),
            palette,
            numpy.int32(len(colors)),
            indices,
        ),
    )
    host_indices = cupy.asnumpy(indices).tobytes()
    alpha = image.getchannel("A").tobytes()
    rows: list[tuple[Cell, ...]] = []
    for y in range(image.height):
        start = y * image.width
        rows.append(
            tuple(
                None if alpha[index] < alpha_threshold else colors[host_indices[index]]
                for index in range(start, start + image.width)
            )
        )
    return tuple(rows)


def convert_image(
    image: Image.Image,
    options: ConversionOptions = ConversionOptions(),
    palette: Sequence[PaletteColor] = DEFAULT_PALETTE,
) -> Pattern:
    """Convert an image into a bead pattern."""
    if len(palette) < 2:
        raise ValueError("色板至少需要 2 种颜色")
    size = _target_size(image, options)
    resized = _resize_image(
        image,
        size,
        options.fit,
        options.height is not None,
        options.preserve_detail,
        options.pixel_size is not None,
    )
    raw = resized.tobytes()
    pixel_count = resized.width * resized.height
    sample_step = max(1, pixel_count // 10_000)
    opaque_rgb = [
        (raw[index], raw[index + 1], raw[index + 2])
        for pixel_index in range(0, pixel_count, sample_step)
        if raw[(index := pixel_index * 4) + 3] >= options.alpha_threshold
    ]
    if not opaque_rgb:
        raise ValueError("当前透明度阈值下，图片中没有可见像素")

    color_limit = (
        suggest_color_count(opaque_rgb, len(palette))
        if options.adaptive_colors
        else min(options.max_colors, len(palette))
    )
    colors = _choose_palette(opaque_rgb, palette, color_limit)
    backend = options.backend
    if backend == "cuda":
        if options.dither:
            backend = "cpu"
        elif not cuda_available():
            raise RuntimeError("未检测到可用的 CUDA 后端，请安装 beadloom[gpu] 并检查显卡驱动")

    if backend == "cuda":
        cells = _map_with_cuda(resized, colors, options.alpha_threshold)
    else:
        cells = _map_with_pillow(
            resized,
            colors,
            options.alpha_threshold,
            options.dither,
        )
    return Pattern(width=size[0], height=size[1], cells=cells, backend=backend)
