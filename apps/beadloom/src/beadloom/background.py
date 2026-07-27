"""Optional local subject extraction for clean transparent edges."""

from __future__ import annotations

from functools import lru_cache
from importlib.util import find_spec
from typing import Any

from PIL import Image

ILLUSTRATION_MODEL = "isnet-anime"
PHOTO_MODEL = "u2net_human_seg"
SUBJECT_MODELS = (ILLUSTRATION_MODEL, PHOTO_MODEL)


def background_removal_available() -> bool:
    """Return whether the optional background-removal runtime is installed."""
    return find_spec("rembg") is not None


@lru_cache(maxsize=len(SUBJECT_MODELS))
def _session(model: str) -> Any:
    try:
        from rembg import new_session  # type: ignore[import-not-found,import-untyped]
    except ImportError as error:
        raise RuntimeError("主体分离需要安装 beadloom[background]") from error
    return new_session(model)


def _rgb_to_lab(rgb: Any, numpy: Any) -> Any:
    """Convert an RGB array to CIE Lab for perceptual ΔE comparisons."""
    values = rgb.astype(numpy.float64) / 255.0
    linear = numpy.where(
        values > 0.04045,
        numpy.power((values + 0.055) / 1.055, 2.4),
        values / 12.92,
    )
    xyz = (
        linear
        @ numpy.asarray(
            (
                (0.4124564, 0.3575761, 0.1804375),
                (0.2126729, 0.7151522, 0.0721750),
                (0.0193339, 0.1191920, 0.9503041),
            )
        ).T
    )
    xyz /= numpy.asarray((0.95047, 1.0, 1.08883))
    delta = 6 / 29
    transformed = numpy.where(
        xyz > delta**3,
        numpy.cbrt(xyz),
        xyz / (3 * delta**2) + 4 / 29,
    )
    return numpy.stack(
        (
            116 * transformed[..., 1] - 16,
            500 * (transformed[..., 0] - transformed[..., 1]),
            200 * (transformed[..., 1] - transformed[..., 2]),
        ),
        axis=-1,
    )


def refine_portrait_mask(image: Image.Image, threshold: int = 24) -> Image.Image:
    """Keep the main connected subject using an adjustable soft-mask threshold."""
    if not 0 <= threshold <= 254:
        raise ValueError("主体保留阈值必须在 0 到 254 之间")
    try:
        import numpy  # type: ignore[import-not-found]
        from scipy import ndimage  # type: ignore[import-not-found,import-untyped]
    except ImportError:
        return image

    alpha = numpy.asarray(image.getchannel("A"))
    labels, count = ndimage.label(
        alpha > threshold,
        structure=numpy.ones((3, 3), dtype=numpy.uint8),
    )
    if count == 0:
        cleaned_alpha = numpy.zeros_like(alpha)
    else:
        sizes = numpy.bincount(labels.ravel())
        sizes[0] = 0
        largest = int(sizes.argmax())
        main_region = labels == largest
        fringe = ndimage.binary_dilation(main_region, iterations=2)
        cleaned_alpha = numpy.where(fringe, alpha, 0).astype(numpy.uint8)

        # Portrait models sometimes punch fully transparent holes into large,
        # flat-color illustration regions. Repair enclosed holes only when the
        # source color clearly differs from a stable border background.
        enclosed = ndimage.binary_fill_holes(fringe)
        holes = enclosed & ~fringe
        if holes.any():
            rgb = numpy.asarray(image.convert("RGB"))
            border = numpy.concatenate(
                (rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]),
                axis=0,
            )
            background = numpy.median(border, axis=0)
            background_lab = _rgb_to_lab(background, numpy)
            border_distance = numpy.linalg.norm(
                _rgb_to_lab(border, numpy) - background_lab,
                axis=1,
            )
            if numpy.percentile(border_distance, 80) < 6:
                color_distance = numpy.linalg.norm(
                    _rgb_to_lab(rgb, numpy) - background_lab,
                    axis=2,
                )
                hole_labels, hole_count = ndimage.label(holes)
                for hole in range(1, hole_count + 1):
                    region = hole_labels == hole
                    if numpy.median(color_distance[region]) > 10:
                        cleaned_alpha[region] = 255
    cleaned = image.copy()
    cleaned.putalpha(Image.fromarray(cleaned_alpha))
    return cleaned


def _keep_largest_alpha_region(image: Image.Image, threshold: int = 64) -> Image.Image:
    """Backward-compatible wrapper for the original connected-region helper."""
    return refine_portrait_mask(image, threshold)


def segment_portrait(
    image: Image.Image,
    model: str = ILLUSTRATION_MODEL,
) -> Image.Image:
    """Generate the model's unmodified soft foreground mask."""
    if model not in SUBJECT_MODELS:
        raise ValueError(f"不支持的主体分离模型：{model}")
    try:
        from rembg import remove  # type: ignore[import-not-found,import-untyped]
    except ImportError as error:
        raise RuntimeError("主体分离需要安装 beadloom[background]") from error

    source = image.convert("RGBA")

    def run(model: str) -> Image.Image:
        result = remove(
            source,
            session=_session(model),
            alpha_matting=False,
            post_process_mask=False,
        )
        if not isinstance(result, Image.Image):
            raise RuntimeError("主体分离模型返回了无法识别的图像")
        segmented = source.copy()
        segmented.putalpha(result.convert("RGBA").getchannel("A"))
        return segmented

    return run(model)


def remove_portrait_background(
    image: Image.Image,
    threshold: int = 24,
    model: str = ILLUSTRATION_MODEL,
) -> Image.Image:
    """Extract a person while preserving the original canvas dimensions."""
    return refine_portrait_mask(segment_portrait(image, model), threshold)
