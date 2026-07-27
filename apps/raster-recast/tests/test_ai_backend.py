import pytest
from PIL import Image
from raster_recast.ai_backend import (
    FluxTextBackend,
    build_edit_prompt,
    expand_box,
    get_inference_profile,
    merge_generated_selection,
    prepare_fluxtext_input,
)


def test_build_edit_prompt_keeps_exact_chinese_and_digits() -> None:
    prompt = build_edit_prompt("张三2026")

    assert "张三2026" in prompt
    assert 'that reads exactly "张三2026"' in prompt
    assert "faithful reconstruction" in prompt
    assert "preserving its typography" in prompt
    assert not prompt.startswith("Replace")


def test_build_edit_prompt_requires_replacement() -> None:
    with pytest.raises(ValueError, match="需要填写新文字"):
        build_edit_prompt("  ")


def test_inference_profiles_offer_fast_and_quality_steps() -> None:
    assert get_inference_profile("fast").steps == 20
    assert get_inference_profile("quality").steps == 28
    with pytest.raises(ValueError, match="未知性能档位"):
        get_inference_profile("unknown")


def test_cancel_current_sends_only_one_cooperative_request() -> None:
    class FakeConnection:
        def __init__(self) -> None:
            self.messages: list[dict[str, str]] = []

        def send(self, message: dict[str, str]) -> None:
            self.messages.append(message)

    backend = FluxTextBackend()
    connection = FakeConnection()
    backend._active_connection = connection  # type: ignore[assignment]

    assert backend.cancel_current()
    assert backend.cancel_current()
    assert connection.messages == [{"operation": "cancel"}]


def test_expand_box_is_clamped_to_image() -> None:
    image = Image.new("RGB", (200, 100))

    assert expand_box(image, (5, 10, 30, 20), 25) == (0, 0, 60, 55)


def test_prepare_fluxtext_input_encodes_selection_as_alpha_mask() -> None:
    image = Image.new("RGB", (100, 80), "white")
    prepared = prepare_fluxtext_input(image, (10, 10, 70, 50), (30, 25, 20, 15))

    assert prepared.mode == "RGBA"
    assert prepared.size == (70, 50)
    assert prepared.getpixel((0, 0))[3] == 255
    assert prepared.getpixel((20, 15))[3] == 0


def test_merge_generated_selection_changes_only_selected_box() -> None:
    original = Image.new("RGB", (100, 80), "white")
    generated = Image.new("RGB", (70, 60), "red")

    result = merge_generated_selection(
        original,
        generated,
        expanded=(10, 10, 70, 60),
        selection=(30, 25, 20, 15),
        blend_margin=0,
        feather=0,
    )

    assert result.crop((30, 25, 50, 40)).getcolors() == [(300, (255, 0, 0))]
    assert result.getpixel((29, 25)) == (255, 255, 255)
    assert result.getpixel((50, 39)) == (255, 255, 255)


def test_merge_generated_selection_blends_nearby_overflow_without_touching_far_pixels() -> None:
    original = Image.new("RGB", (100, 80), "white")
    generated = Image.new("RGB", (70, 60), "red")

    result = merge_generated_selection(
        original,
        generated,
        expanded=(10, 10, 70, 60),
        selection=(30, 25, 20, 15),
        blend_margin=10,
        feather=2,
    )

    assert result.getpixel((25, 30)) != (255, 255, 255)
    assert result.getpixel((15, 30)) == (255, 255, 255)
    assert result.getpixel((55, 30)) != (255, 255, 255)
    assert result.getpixel((65, 30)) == (255, 255, 255)
