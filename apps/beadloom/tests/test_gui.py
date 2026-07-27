import time
from pathlib import Path
from typing import cast

import pytest
from beadloom import gui as gui_module
from beadloom.background import ILLUSTRATION_MODEL, PHOTO_MODEL
from beadloom.gui import BeadloomWindow, ImageCanvas
from PIL import Image
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance()
    if isinstance(instance, QApplication):
        return instance
    return QApplication([])


def test_canvas_zoom_clamps_to_safe_limits(app: QApplication) -> None:
    canvas = ImageCanvas("test")
    assert canvas.viewport().metaObject().className() != "QOpenGLWidget"
    canvas.resize(640, 480)
    canvas.set_image(Image.new("RGB", (800, 600), "white"))
    canvas.actual_size()
    canvas.zoom(100)
    assert canvas.transform().m11() == pytest.approx(16)
    canvas.zoom(0.0001)
    assert canvas.transform().m11() == pytest.approx(0.05)
    canvas.close()


def test_window_loads_and_generates_pattern(app: QApplication, tmp_path) -> None:
    path = tmp_path / "photo.png"
    Image.new("RGB", (80, 40), "#E45745").save(path)
    window = BeadloomWindow(history_path=tmp_path / "history.sqlite3")
    screen = app.primaryScreen()
    assert screen is not None
    assert window.width() <= screen.availableGeometry().width()
    assert window.height() <= screen.availableGeometry().height()
    window.background_check.setChecked(False)
    window.load_image(path)

    assert window.size_slider.minimum() == 1
    assert window.pixel_size_spin.minimum() == 1
    assert window.size_slider.maximum() == 80
    assert window.pixel_size_spin.maximum() == 80

    deadline = time.monotonic() + 3
    while (
        window.pattern is None or not window.tabs.isTabEnabled(2)
    ) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert window.pattern is not None
    assert (window.pattern.width, window.pattern.height) == (80, 40)
    assert window.tabs.isTabEnabled(1)
    assert window.tabs.isTabEnabled(2)
    assert window.usage_list.count() > 0
    assert "实际 3,200 颗 · 占 100.0%" in window.size_summary.text()

    window.adaptive_colors_check.setChecked(False)
    assert window.colors_slider.isEnabled()
    window.size_slider.setValue(2)
    deadline = time.monotonic() + 3
    while window.pattern.width != 40 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert (window.pattern.width, window.pattern.height) == (40, 20)
    window.close()


def test_size_summary_distinguishes_grid_capacity_from_actual_beads(
    app: QApplication, tmp_path
) -> None:
    path = tmp_path / "cutout.png"
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 0))
    for y in range(10):
        for x in range(10):
            image.putpixel((x, y), (255, 0, 0, 255))
    image.save(path)

    window = BeadloomWindow(history_path=tmp_path / "history.sqlite3")
    window.background_check.setChecked(False)
    window.load_image(path)

    deadline = time.monotonic() + 3
    while window.pattern is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert window.pattern is not None
    assert window.pattern.width * window.pattern.height == 400
    assert window.pattern.bead_count == 100
    assert "画布 20 × 20 · 400 格" in window.size_summary.text()
    assert "实际 100 颗 · 占 25.0%" in window.size_summary.text()
    assert "底板 10.0 cm × 10.0 cm" in window.physical_size_summary.text()
    assert "主体 5.0 cm × 5.0 cm" in window.physical_size_summary.text()
    window.bead_diameter_spin.setValue(2.5)
    assert "底板 5.0 cm × 5.0 cm" in window.physical_size_summary.text()
    assert "主体 2.5 cm × 2.5 cm" in window.physical_size_summary.text()
    window.close()


def test_cached_subject_segmentation_can_be_toggled(app: QApplication, tmp_path) -> None:
    path = tmp_path / "portrait.png"
    Image.new("RGB", (20, 20), "blue").save(path)
    window = BeadloomWindow(history_path=tmp_path / "history.sqlite3")
    assert window.subject_model_combo.currentData() == ILLUSTRATION_MODEL
    window.background_check.setChecked(False)
    window.load_image(path)
    cutout = Image.new("RGBA", (20, 20), (255, 0, 0, 0))
    cutout.putpixel((10, 10), (255, 0, 0, 255))
    window.segmented_image = cutout
    window.background_check.setEnabled(True)

    window.background_check.setChecked(True)
    assert window.image is window.cutout_image
    assert window.image is not None
    assert cast(tuple[int, int, int, int], window.image.getpixel((10, 10)))[3] == 255

    window.background_check.setChecked(False)
    assert window.image is window.original_image
    window.subject_model_combo.setCurrentIndex(1)
    assert window.subject_model_combo.currentData() == PHOTO_MODEL
    assert window.segmented_image is None
    window.close()


def test_cartoon_result_is_cached_while_pattern_controls_change(
    app: QApplication, tmp_path, monkeypatch
) -> None:
    path = tmp_path / "portrait.png"
    Image.new("RGB", (40, 30), "blue").save(path)
    calls = 0

    def fake_cartoonize(image: Image.Image) -> Image.Image:
        nonlocal calls
        calls += 1
        return Image.new("RGB", image.size, "orange")

    monkeypatch.setattr(gui_module, "cartoonize_portrait", fake_cartoonize)
    window = BeadloomWindow(history_path=tmp_path / "history.sqlite3")
    window.cartoon_check.setEnabled(True)
    window.load_image(path)
    window.cartoon_check.setChecked(True)

    deadline = time.monotonic() + 3
    while window.cartoon_image is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert window.cartoon_image is not None
    assert window.image is window.cartoon_image
    assert calls == 1

    window.size_slider.setValue(2)
    app.processEvents()
    assert calls == 1

    window.cartoon_check.setChecked(False)
    assert window.image is window.original_image
    window.cartoon_check.setChecked(True)
    assert window.image is window.cartoon_image
    assert calls == 1
    window.close()


def test_successful_export_is_saved_to_history(app: QApplication, tmp_path) -> None:
    path = tmp_path / "photo.png"
    Image.new("RGB", (8, 4), "#E45745").save(path)
    history_path = tmp_path / "data" / "history.sqlite3"
    window = BeadloomWindow(history_path=history_path)
    window.background_check.setChecked(False)
    window.load_image(path)

    deadline = time.monotonic() + 3
    while window.pattern is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert window.pattern is not None
    window.output_dir = tmp_path / "exports"
    window.output_name_input.setText("sample")
    window.export_pattern()

    assert window.history_repository is not None
    entries = window.history_repository.recent()
    assert len(entries) == 1
    draft = entries[0].draft
    assert draft.output_stem == "sample"
    assert draft.grid_width == 8
    assert draft.grid_height == 4
    assert draft.bead_count == 32
    assert draft.board_width_mm == 40
    assert draft.board_height_mm == 20
    assert Path(draft.preview_path).exists()
    window.close()
