import json
import subprocess
import sys
from pathlib import Path

from beadloom.desktop_worker import handle_request
from PIL import Image


def _source(path: Path) -> None:
    image = Image.new("RGBA", (48, 32), (0, 0, 0, 0))
    for y in range(4, 28):
        for x in range(8, 40):
            image.putpixel((x, y), (220, 60 + y, 40 + x, 255))
    image.save(path)


def test_inspect_and_preview_return_desktop_payload(tmp_path: Path) -> None:
    source = tmp_path / "portrait.png"
    _source(source)

    inspected = handle_request({"action": "inspect", "source_path": str(source)})
    preview = handle_request(
        {
            "action": "preview",
            "source_path": str(source),
            "pixel_size": 4,
            "adaptive_colors": False,
            "max_colors": 8,
            "backend": "cpu",
        }
    )

    assert inspected["source_width"] == 48
    assert inspected["source_data_url"].startswith("data:image/png;base64,")
    assert preview["grid_width"] == 12
    assert preview["grid_height"] == 8
    assert preview["bead_count"] == 48
    assert preview["preview_data_url"].startswith("data:image/png;base64,")
    assert preview["backend"] == "cpu"
    assert preview["palette"]["id"] == "mard-standard-221"
    assert preview["palette_size"] == 221


def test_capabilities_list_selectable_built_in_palettes() -> None:
    capabilities = handle_request({"action": "capabilities"})

    assert capabilities["default_palette_id"] == "mard-standard-221"
    assert [palette["id"] for palette in capabilities["palettes"]] == [
        "mard-standard-221",
        "artkal-s-midi-2024",
        "starter-36",
    ]
    assert capabilities["palettes"][0]["catalog_size"] == 291
    assert capabilities["palettes"][0]["matchable_size"] == 221


def test_export_records_sqlite_history(tmp_path: Path) -> None:
    source = tmp_path / "portrait.png"
    output = tmp_path / "output"
    history_path = tmp_path / "history.sqlite3"
    _source(source)
    request = {
        "source_path": str(source),
        "pixel_size": 4,
        "adaptive_colors": False,
        "max_colors": 8,
        "backend": "cpu",
        "history_path": str(history_path),
    }

    exported = handle_request(
        {
            **request,
            "action": "export",
            "output_dir": str(output),
            "output_stem": "pattern",
        }
    )
    history = handle_request(
        {
            "action": "history",
            "history_path": str(history_path),
        }
    )

    assert Path(exported["files"]["preview"]).is_file()
    assert Path(exported["files"]["csv"]).is_file()
    assert Path(exported["files"]["json"]).is_file()
    assert history["database_path"] == str(history_path)
    assert history["entries"][0]["source_path"] == str(source)
    assert history["entries"][0]["bead_count"] == exported["bead_count"]


def test_worker_serves_multiple_requests_in_one_process(tmp_path: Path) -> None:
    source = tmp_path / "portrait.png"
    _source(source)
    process = subprocess.Popen(
        [sys.executable, "-m", "beadloom.desktop_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    for _ in range(2):
        process.stdin.write(json.dumps({"action": "inspect", "source_path": str(source)}) + "\n")
        process.stdin.flush()
        response = json.loads(process.stdout.readline())
        assert response["ok"] is True
        assert response["data"]["source_width"] == 48
    process.stdin.close()
    assert process.wait(timeout=5) == 0
