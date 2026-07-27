from typing import cast

import pytest
from beadloom.background import (
    _keep_largest_alpha_region,
    refine_portrait_mask,
    segment_portrait,
)
from PIL import Image, ImageDraw


def test_keeps_only_largest_detached_subject() -> None:
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 12, 17), fill=(255, 0, 0, 255))
    draw.rectangle((16, 16, 18, 18), fill=(0, 0, 255, 255))

    cleaned = _keep_largest_alpha_region(image)

    assert cast(tuple[int, int, int, int], cleaned.getpixel((5, 5)))[3] == 255
    assert cast(tuple[int, int, int, int], cleaned.getpixel((17, 17)))[3] == 0


def test_lower_threshold_keeps_low_confidence_main_subject() -> None:
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 13, 17), fill=(255, 255, 255, 32))
    draw.rectangle((17, 17, 18, 18), fill=(255, 0, 0, 255))

    relaxed = refine_portrait_mask(image, threshold=24)
    strict = refine_portrait_mask(image, threshold=64)

    assert cast(tuple[int, int, int, int], relaxed.getpixel((5, 5)))[3] == 32
    assert cast(tuple[int, int, int, int], strict.getpixel((5, 5)))[3] == 0


def test_repairs_non_background_hole_inside_main_subject() -> None:
    image = Image.new("RGBA", (30, 30), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 27, 27), fill=(220, 80, 60, 255))
    draw.rectangle((6, 6, 12, 12), fill=(220, 80, 60, 0))
    draw.rectangle((17, 17, 23, 23), fill=(255, 255, 255, 0))

    cleaned = refine_portrait_mask(image)

    assert cast(tuple[int, int, int, int], cleaned.getpixel((9, 9)))[3] == 255
    assert cast(tuple[int, int, int, int], cleaned.getpixel((20, 20)))[3] == 0


def test_rejects_unknown_subject_model_before_inference() -> None:
    with pytest.raises(ValueError, match="不支持的主体分离模型"):
        segment_portrait(Image.new("RGB", (2, 2)), "unknown")
