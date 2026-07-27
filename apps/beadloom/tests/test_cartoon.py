from pathlib import Path

from beadloom.cartoon import cartoonization_available
from beadloom.cartoon_worker import _inference_size


def test_cartoon_inference_preserves_aspect_ratio() -> None:
    assert _inference_size(2400, 1200) == (1024, 512)
    assert _inference_size(640, 480) == (640, 480)


def test_cartoon_runtime_detection_is_boolean() -> None:
    assert isinstance(cartoonization_available(), bool)
    assert Path(__file__).is_file()
